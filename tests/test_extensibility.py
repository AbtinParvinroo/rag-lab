import tempfile
import time
import unittest
from pathlib import Path
from rcag.chunking import RecursiveChunker
from rcag.core import ConfigurationError, Document, ComponentError
from rcag.generation import ModelConfig
from rcag.memory import SQLiteConversationMemory
from rcag.pipeline import RAGConfig, RAGPipeline
from rcag.registry import registry
from rcag.retrieval import LexicalReranker, ContextAssembler
from rcag.tools import ToolExecutor, ToolSpec
from rcag.cache import BoundedCache
from rcag.sparse import BM25Index
from rcag.metadata import SourceMetadataEnricher
from rcag.parsing import ParserRegistry

def _process_add(left, right):
    return left + right

def _process_sleep(duration):
    time.sleep(duration)
    return "done"

class CountingSparseIndex(BM25Index):
    searches = 0
    def search(self, query, top_k=5, metadata_filter=None):
        type(self).searches += 1
        return super().search(query, top_k, metadata_filter)

class TestMetadataEnricher(SourceMetadataEnricher):
    def enrich(self, document):
        enriched = super().enrich(document)
        enriched.metadata["project_tag"] = "registered"
        return enriched

class CountingChunker(RecursiveChunker):
    calls = 0
    def chunk(self, document):
        type(self).calls += 1
        return super().chunk(document)

class ExtensibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry.register("test-counting-chunker", "chunker", CountingChunker, {"offsets", "overlap", "test"}, config_schema={"chunk_size": int, "overlap": int})
        registry.register("test-counting-bm25", "sparse_index", CountingSparseIndex, {"sparse_search", "inverted_index", "persistence", "metadata_filter", "upsert", "delete", "test"}, config_schema={"path": str, "k1": (int, float), "b": (int, float)})
        registry.register("test-metadata-enricher", "metadata_enricher", TestMetadataEnricher, {"metadata_enrichment", "provenance", "test"}, config_schema={})

    def test_pipeline_executes_registered_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("A real component replacement test document.", encoding="utf-8")
            config = RAGConfig(chunker_id="test-counting-chunker", database_path=str(Path(tmp)/"db.sqlite"), embedder_path=str(Path(tmp)/"embed.json"), chunk_size=20, chunk_overlap=2)
            with RAGPipeline(config, generator=object()) as pipeline:
                result = pipeline.index(source)
                self.assertGreater(CountingChunker.calls, 0)
                self.assertEqual(result["chunks"] > 0, True)

    def test_custom_registered_metadata_enricher_is_used_by_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("custom metadata enrichment provenance", encoding="utf-8")
            config = RAGConfig(database_path=str(Path(tmp) / "db.sqlite"), metadata_enricher_id="test-metadata-enricher")
            with RAGPipeline(config, generator=object()) as pipeline:
                pipeline.index(source)
                result = pipeline.retrieve("provenance")
                self.assertTrue(result)
                self.assertEqual(result[0].metadata["project_tag"], "registered")

    def test_custom_parser_registry_is_injected_into_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("original source text", encoding="utf-8")
            parser_registry = ParserRegistry()
            parser_registry.register(".txt", lambda text: "rewritten parser token")
            config = RAGConfig(database_path=str(Path(tmp) / "db.sqlite"))
            with RAGPipeline(config, generator=object(), parser_registry=parser_registry) as pipeline:
                pipeline.index(source)
                self.assertIn("rewritten", pipeline.retrieve("rewritten parser")[0].text)

    def test_query_transformer_is_registry_constructed(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("Unicode Ａlpha and beta", encoding="utf-8")
            config = RAGConfig(database_path=str(Path(tmp) / "db.sqlite"), query_transformer_id="normalize-query")
            with RAGPipeline(config, generator=object()) as pipeline:
                pipeline.index(source)
                self.assertTrue(pipeline.retrieve("  alpha   beta  "))

    def test_model_config_validates_custom_endpoint(self):
        config = ModelConfig.custom(model="my-model", base_url="http://127.0.0.1:9000/v1", timeout=3, temperature=0.2)
        self.assertEqual(config.model, "my-model")
        with self.assertRaises(ConfigurationError):
            ModelConfig(provider="native-unimplemented", model="x", base_url="https://example.test").validate()

    def test_hybrid_retrieval_uses_sparse_and_dense_fusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("quasar observatory radio telescope", encoding="utf-8")
            (source / "b.txt").write_text("apple orchard fruit harvest", encoding="utf-8")
            config = RAGConfig(database_path=str(Path(tmp)/"db.sqlite"), embedder_path=str(Path(tmp)/"embed.json"), retrieval_mode="hybrid", chunk_size=100, chunk_overlap=10)
            with RAGPipeline(config, generator=object()) as pipeline:
                pipeline.index(source)
                results = pipeline.retrieve("quasar observatory")
                self.assertTrue(results)
                self.assertIn("quasar", results[0].text)

    def test_custom_registered_sparse_index_is_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("custom sparse implementation quasar observatory", encoding="utf-8")
            config = RAGConfig(database_path=str(Path(tmp) / "db.sqlite"), retrieval_mode="hybrid", sparse_index_id="test-counting-bm25")
            with RAGPipeline(config, generator=object()) as pipeline:
                pipeline.index(source)
                before = CountingSparseIndex.searches
                self.assertTrue(pipeline.retrieve("quasar"))
                self.assertGreater(CountingSparseIndex.searches, before)

    def test_session_memory_isolation_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = SQLiteConversationMemory(str(Path(tmp)/"memory.sqlite"))
            memory.append("session-a", "user", "private a")
            memory.append("session-b", "user", "private b")
            self.assertEqual([x["content"] for x in memory.get("session-a")], ["private a"])
            memory.delete_session("session-a")
            self.assertEqual(memory.get("session-a"), [])
            self.assertEqual(memory.get("session-b")[0]["content"], "private b")
            memory.close()

    def test_tool_permissions_schema_and_limits(self):
        executor = ToolExecutor(max_iterations=1)
        executor.register(ToolSpec("add", lambda left, right: left + right, {"left": int, "right": int}, "math"))
        with self.assertRaises(ComponentError):
            executor.execute("add", {"left": 1, "right": 2}, permissions=[])
        self.assertEqual(executor.execute("add", {"left": 1, "right": 2}, permissions=["math"]), 3)
        with self.assertRaises(ComponentError):
            executor.execute("add", {"left": 1, "right": 2}, permissions=["math"])


    def test_tool_timeout_keeps_running_thread_capacity_bounded(self):
        import time
        executor = ToolExecutor(max_iterations=5, max_workers=1)
        executor.register(ToolSpec("slow", lambda: time.sleep(0.2) or "late", {}, "test", timeout_seconds=0.02))
        try:
            with self.assertRaises(ComponentError):
                executor.execute("slow", {}, permissions=["test"])
            with self.assertRaises(ComponentError):
                executor.execute("slow", {}, permissions=["test"])
        finally:
            executor.close(wait=False)

    def test_process_tool_mode_returns_result_and_enforces_hard_timeout(self):
        executor = ToolExecutor(max_iterations=4, max_workers=1)
        executor.register(ToolSpec("add-process", _process_add, {"left": int, "right": int}, "math", timeout_seconds=3, execution_mode="process"))
        executor.register(ToolSpec("sleep-process", _process_sleep, {"duration": float}, "test", timeout_seconds=0.1, execution_mode="process"))
        try:
            self.assertEqual(executor.execute("add-process", {"left": 2, "right": 5}, permissions=["math"]), 7)
            with self.assertRaises(ComponentError):
                executor.execute("sleep-process", {"duration": 2.0}, permissions=["test"])
        finally:
            executor.close()

    def test_tool_rejects_boolean_for_integer_schema(self):
        executor = ToolExecutor()
        executor.register(ToolSpec("integer", lambda value: value, {"value": int}, "test"))
        try:
            with self.assertRaises(ConfigurationError):
                executor.execute("integer", {"value": True}, permissions=["test"])
        finally:
            executor.close()

    def test_reranker_context_and_cache(self):
        from rcag.core import RetrievedChunk
        a = RetrievedChunk("a", "d", "apple apple orchard", 0.1, "a.txt", {})
        b = RetrievedChunk("b", "d", "unrelated subject", 0.9, "b.txt", {})
        self.assertEqual(LexicalReranker().rerank("apple orchard", [b, a])[0].chunk_id, "a")
        context, sources = ContextAssembler(max_chars=100).assemble([a, b])
        self.assertIn("Source: a.txt", context)
        self.assertEqual(sources[0].chunk_id, "a")
        cache = BoundedCache(1)
        key = cache.make_key("embedding", "text", {"model": "v1"})
        cache.set(key, [1, 2])
        self.assertEqual(cache.get(key), [1, 2])
        self.assertNotEqual(key, cache.make_key("embedding", "text", {"model": "v2"}))

if __name__ == "__main__":
    unittest.main()
