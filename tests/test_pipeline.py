import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from rcag.core import ComponentError, ConfigurationError
from rcag.generation import OpenAICompatibleGenerator
from rcag.pipeline import RAGConfig, RAGPipeline

class Handler(BaseHTTPRequestHandler):
    requests_seen = []
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.__class__.requests_seen.append(payload)
        body = json.dumps({"choices": [{"message": {"content": "The indexed note says the sky is blue."}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass

class PipelineTests(unittest.TestCase):
    def test_real_local_vertical_slice_and_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "knowledge"
            source.mkdir()
            (source / "sky.txt").write_text("The sky is blue. The ocean is vast.", encoding="utf-8")
            (source / "fruit.md").write_text("Apples grow on trees in orchards.", encoding="utf-8")
            server = HTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            config = RAGConfig(database_path=str(base / "index.sqlite3"), embedder_path=str(base / "tfidf.json"), llm_base_url=f"http://127.0.0.1:{server.server_port}/v1", llm_model="test-local", chunk_size=80, chunk_overlap=10)
            try:
                with RAGPipeline(config) as pipeline:
                    indexed = pipeline.index(source)
                    self.assertEqual(indexed["documents"], 2)
                    result = pipeline.invoke("What color is the sky?")
                    self.assertIn("blue", result.answer)
                    self.assertGreaterEqual(len(result.sources), 1)
                    self.assertTrue(any(item["source"].endswith("sky.txt") for item in result.sources))
                    self.assertGreater(result.diagnostics["retrieved_chunks"], 0)
                with RAGPipeline(config) as reopened:
                    reopened.load_index()
                    self.assertGreater(len(reopened.retrieve("apples orchard")), 0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


    def test_failed_rebuild_preserves_active_generation(self):
        from rcag.embedding import TfidfEmbedder
        class FailingEmbedder(TfidfEmbedder):
            fail = False
            def embed_batch(self, texts):
                if type(self).fail:
                    raise RuntimeError("intentional embedding failure")
                return super().embed_batch(texts)
        from rcag.registry import registry
        try:
            registry.register("test-failing-embedder", "embedder", FailingEmbedder, {"batch", "test"}, config_schema={"max_features": int})
        except ConfigurationError:
            pass
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "note.txt").write_text("stable generation content", encoding="utf-8")
            config = RAGConfig(embedder_id="test-failing-embedder", embedder_config={"max_features": 100}, database_path=str(base / "index.sqlite3"), embedder_path=str(base / "legacy.json"))
            with RAGPipeline(config, generator=object()) as pipeline:
                first = pipeline.index(source)
                active_manifest = Path(first["manifest_path"]).read_text(encoding="utf-8")
                FailingEmbedder.fail = True
                with self.assertRaises(RuntimeError):
                    pipeline.index(source)
                self.assertEqual(Path(first["manifest_path"]).read_text(encoding="utf-8"), active_manifest)
                self.assertEqual(pipeline._active_generation, first["generation_id"])
                self.assertTrue(pipeline.retrieve("stable generation"))
                FailingEmbedder.fail = False


    def test_embedder_artifact_failure_preserves_previous_generation(self):
        from rcag.embedding import TfidfEmbedder
        from rcag.registry import registry
        class FailingSaveEmbedder(TfidfEmbedder):
            fail_save = False
            def save(self, path):
                if type(self).fail_save:
                    raise OSError("intentional artifact persistence failure")
                return super().save(path)
        try:
            registry.register("test-failing-save-embedder", "embedder", FailingSaveEmbedder, {"batch", "test"}, config_schema={"max_features": int})
        except ConfigurationError:
            pass
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "note.txt").write_text("artifact persistence consistency", encoding="utf-8")
            config = RAGConfig(embedder_id="test-failing-save-embedder", embedder_config={"max_features": 100}, database_path=str(base / "index.sqlite3"))
            with RAGPipeline(config, generator=object()) as pipeline:
                first = pipeline.index(source)
                old_manifest = Path(first["manifest_path"]).read_text(encoding="utf-8")
                FailingSaveEmbedder.fail_save = True
                try:
                    with self.assertRaises(OSError):
                        pipeline.index(source)
                    self.assertEqual(Path(first["manifest_path"]).read_text(encoding="utf-8"), old_manifest)
                    self.assertEqual(pipeline._active_generation, first["generation_id"])
                    self.assertTrue(pipeline.retrieve("artifact consistency"))
                finally:
                    FailingSaveEmbedder.fail_save = False

    def test_manifest_activation_failure_preserves_previous_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "note.txt").write_text("manifest activation consistency", encoding="utf-8")
            config = RAGConfig(database_path=str(base / "index.sqlite3"), embedder_path=str(base / "legacy.json"))
            with RAGPipeline(config, generator=object()) as pipeline:
                first = pipeline.index(source)
                old_manifest = Path(first["manifest_path"]).read_text(encoding="utf-8")
                original_atomic_json = pipeline._atomic_json
                def fail_activation(target, payload):
                    if Path(target) == pipeline._manifest_path:
                        raise OSError("intentional activation failure")
                    return original_atomic_json(target, payload)
                pipeline._atomic_json = fail_activation
                with self.assertRaises(OSError):
                    pipeline.index(source)
                self.assertEqual(Path(first["manifest_path"]).read_text(encoding="utf-8"), old_manifest)
                self.assertEqual(pipeline._active_generation, first["generation_id"])
                self.assertTrue(pipeline.retrieve("manifest activation"))

    def test_hybrid_retrieval_respects_top_k_and_generator_receives_context(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            for index in range(8):
                (source / f"doc{index}.txt").write_text(
                    f"common topic token{index} quasar observatory signal {index}", encoding="utf-8")
            seen = {}

            class RecordingGenerator:
                def generate(self, query, context):
                    seen["query"], seen["context"] = query, context
                    return "answer"

            config = RAGConfig(database_path=str(base / "index.sqlite3"), retrieval_mode="hybrid",
                               top_k=3, chunk_size=200, chunk_overlap=20)
            with RAGPipeline(config, generator=RecordingGenerator()) as pipeline:
                pipeline.index(source)
                results = pipeline.retrieve("quasar observatory")
                self.assertEqual(len(results), 3)
                outcome = pipeline.invoke("quasar observatory")
                self.assertEqual(outcome.answer, "answer")
                self.assertEqual(seen["query"], "quasar observatory")
                self.assertIn("quasar observatory", seen["context"])
                self.assertEqual(outcome.diagnostics["retrieved_chunks"], 3)

    def test_hybrid_index_generation_recovers_sparse_and_dense_indexes(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "a.txt").write_text("quasar telescope observatory", encoding="utf-8")
            (source / "b.txt").write_text("apple orchard fruit", encoding="utf-8")
            config = RAGConfig(database_path=str(base / "index.sqlite3"), retrieval_mode="hybrid")
            with RAGPipeline(config, generator=object()) as pipeline:
                result = pipeline.index(source)
                manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
                self.assertTrue(Path(manifest["sparse_index_path"]).is_file())
                self.assertTrue(pipeline.retrieve("quasar observatory"))
            with RAGPipeline(config, generator=object()) as reopened:
                reopened.load_index()
                self.assertTrue(reopened.retrieve("quasar observatory"))
                self.assertEqual(reopened.sparse_index.count(), manifest["chunk_count"])

    def test_stale_staging_directories_are_cleaned_but_recent_ones_remain(self):
        import os
        import time
        with tempfile.TemporaryDirectory() as directory:
            config = RAGConfig(database_path=str(Path(directory) / "index.sqlite3"))
            generation_root = Path(directory) / "index.sqlite3.generations"
            generation_root.mkdir()
            stale = generation_root / ".staging-old"
            recent = generation_root / ".staging-recent"
            stale.mkdir()
            recent.mkdir()
            old_time = time.time() - 3 * 86400
            os.utime(stale, (old_time, old_time))
            source = Path(directory) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("staging cleanup check", encoding="utf-8")
            with RAGPipeline(config, generator=object()) as pipeline:
                pipeline.index(source)
                self.assertFalse(stale.exists())
                self.assertTrue(recent.exists())

    def test_corrupt_manifest_is_rejected_without_claiming_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "a.txt").write_text("manifest corruption test", encoding="utf-8")
            config = RAGConfig(database_path=str(base / "index.sqlite3"))
            with RAGPipeline(config, generator=object()) as pipeline:
                result = pipeline.index(source)
            Path(result["manifest_path"]).write_text("{broken", encoding="utf-8")
            with RAGPipeline(config, generator=object()) as reopened:
                with self.assertRaises(ConfigurationError):
                    reopened.load_index()

    def test_incompatible_index_pipeline_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "a.txt").write_text("pipeline fingerprint compatibility", encoding="utf-8")
            original = RAGConfig(database_path=str(base / "index.sqlite3"), chunk_size=300, chunk_overlap=20)
            with RAGPipeline(original, generator=object()) as pipeline:
                pipeline.index(source)
            incompatible = RAGConfig(database_path=str(base / "index.sqlite3"), chunk_size=200, chunk_overlap=20)
            with RAGPipeline(incompatible, generator=object()) as reopened:
                with self.assertRaises(ConfigurationError):
                    reopened.load_index()

    def test_corrupt_sparse_artifact_is_rejected_and_store_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "a.txt").write_text("sparse artifact corruption test", encoding="utf-8")
            config = RAGConfig(database_path=str(base / "index.sqlite3"), retrieval_mode="hybrid")
            with RAGPipeline(config, generator=object()) as pipeline:
                result = pipeline.index(source)
            manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
            Path(manifest["sparse_index_path"]).write_bytes(b"not a sqlite database")
            with RAGPipeline(config, generator=object()) as reopened:
                with self.assertRaises(ConfigurationError):
                    reopened.load_index()
                self.assertIsNone(reopened.store)

    def test_manifest_records_generation_and_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "note.txt").write_text("generation manifest verification", encoding="utf-8")
            config = RAGConfig(database_path=str(base / "index.sqlite3"), embedder_path=str(base / "legacy.json"))
            with RAGPipeline(config, generator=object()) as pipeline:
                result = pipeline.index(source)
                manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
                self.assertEqual(manifest["status"], "complete")
                self.assertEqual(manifest["schema_version"], 2)
                self.assertEqual(manifest["generation_id"], result["generation_id"])
                self.assertGreater(manifest["vector_dimension"], 0)
                self.assertTrue(Path(manifest["store_path"]).exists())


    def test_configuration_json_round_trip_and_schema_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = RAGConfig(top_k=7, retrieval_mode="hybrid")
            config.to_json(path)
            loaded = RAGConfig.from_json(path)
            self.assertEqual(loaded.top_k, 7)
            self.assertEqual(loaded.schema_version, 1)
            path.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                RAGConfig.from_json(path)

    def test_configuration_rejects_unknown_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{"unknown_option": true}', encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                RAGConfig.from_json(path)

    def test_pipeline_validates_structured_output_and_real_citation_ids(self):
        class CitationGenerator:
            def generate(self, query, context):
                import re
                chunk_id = re.search(r"Chunk: ([0-9a-f]+)", context).group(1)
                return json.dumps({"answer": "supported response", "citations": [chunk_id]})
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "a.txt").write_text("source attribution validation test", encoding="utf-8")
            config = RAGConfig(database_path=str(base / "index.sqlite3"), output_required_fields=["answer"], output_field_types={"answer": "str", "citations": "list"}, validate_citations=True)
            with RAGPipeline(config, generator=CitationGenerator()) as pipeline:
                pipeline.index(source)
                result = pipeline.invoke("source attribution")
                self.assertEqual(result.diagnostics["output_validation"], "passed")

    def test_pipeline_rejects_unknown_citation_ids(self):
        class InvalidCitationGenerator:
            def generate(self, query, context):
                return json.dumps({"answer": "unsupported", "citations": ["not-a-retrieved-chunk"]})
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "docs"
            source.mkdir()
            (source / "a.txt").write_text("citation validation source", encoding="utf-8")
            config = RAGConfig(database_path=str(base / "index.sqlite3"), output_required_fields=["answer"], output_field_types={"answer": "str", "citations": "list"}, validate_citations=True)
            with RAGPipeline(config, generator=InvalidCitationGenerator()) as pipeline:
                pipeline.index(source)
                with self.assertRaises(ComponentError):
                    pipeline.invoke("citation source")

    def test_llm_rejects_bad_scheme(self):
        with self.assertRaises(ConfigurationError):
            OpenAICompatibleGenerator("file:///etc/passwd", "model")

    def test_llm_rejects_credentials_embedded_in_url(self):
        with self.assertRaises(ConfigurationError):
            OpenAICompatibleGenerator("https://user:secret@example.test/v1", "model")

    def test_llm_can_disable_private_endpoints(self):
        with self.assertRaises(ConfigurationError):
            OpenAICompatibleGenerator("http://127.0.0.1:8000/v1", "model", allow_private_endpoint=False)

if __name__ == "__main__":
    unittest.main()
