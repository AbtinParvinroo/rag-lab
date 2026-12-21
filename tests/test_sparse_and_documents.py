import json
import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace

from rcag.core import ComponentError, Document
from rcag.ingestion import LocalFileIngestor
from rcag.parsing import default_parser_registry
from rcag.sparse import BM25Index
from rcag.chunking import RecursiveChunker
from rcag.cleaning import TextCleaner
from rcag.pipeline import RAGConfig, RAGPipeline
from rcag.vector_store import FaissVectorStore, QdrantVectorStore
from rcag.generation import OpenAICompatibleGenerator
from rcag.embedding import OpenAICompatibleEmbedder


class SparseIndexTests(unittest.TestCase):
    def _chunks(self):
        chunker = RecursiveChunker(chunk_size=500, overlap=0)
        return [
            chunker.chunk(Document("doc-a", "quasar observatory radio telescope quasar", "a.txt", {"group": "astro", "source": "a.txt"}))[0],
            chunker.chunk(Document("doc-b", "apple orchard fruit harvest", "b.txt", {"group": "food", "source": "b.txt"}))[0],
            chunker.chunk(Document("doc-c", "radio astronomy and a distant quasar", "c.txt", {"group": "astro", "source": "c.txt"}))[0],
        ]

    def test_bm25_ranking_filter_update_delete_and_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "bm25.sqlite")
            chunks = self._chunks()
            index = BM25Index(path)
            index.replace_all(chunks)
            self.assertEqual(index.count(), 3)
            results = index.search("quasar observatory", top_k=3)
            self.assertEqual(results[0].chunk_id, chunks[0].chunk_id)
            self.assertEqual(index.search("quasar", metadata_filter={"group": "food"}), [])
            changed_chunk = replace(chunks[1], text="quasar apple orchard", metadata={"group": "food", "source": "b.txt"})
            index.upsert([changed_chunk])
            self.assertEqual(index.count(), 3)
            index.delete([chunks[2].chunk_id])
            self.assertEqual(index.count(), 2)
            index.close()
            reopened = BM25Index(path)
            try:
                self.assertEqual(reopened.count(), 2)
                self.assertEqual(reopened.search("quasar", top_k=2)[0].chunk_id, chunks[0].chunk_id)
            finally:
                reopened.close()

    def test_empty_and_unicode_queries_are_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = BM25Index(str(Path(tmp) / "bm25.sqlite"))
            try:
                index.replace_all(self._chunks())
                self.assertEqual(index.search("   "), [])
                self.assertTrue(index.search("astronomy quasar"))
            finally:
                index.close()


class DocumentParserTests(unittest.TestCase):
    def test_html_removes_script_and_extracts_title(self):
        parser = default_parser_registry()
        document = Document("id", '<html><head><title>Guide</title><script>secret()</script></head><body><h1>Hello</h1><p>World &amp; more</p></body></html>', "page.html", {})
        parsed = parser.parse(document)
        self.assertIn("Guide", parsed.text)
        self.assertIn("World & more", parsed.text)
        self.assertNotIn("secret", parsed.text)
        self.assertEqual(parsed.metadata["html_title"], "Guide")

    def test_csv_and_json_structural_metadata(self):
        parser = default_parser_registry()
        csv_doc = parser.parse(Document("c", "name,city\nAda,London\nLin,Tehran\n", "people.csv", {}))
        self.assertEqual(csv_doc.metadata["csv_row_count"], 2)
        self.assertEqual(csv_doc.metadata["csv_columns"], ["name", "city"])
        self.assertIn("Ada", csv_doc.text)
        json_doc = parser.parse(Document("j", '{"name":"Ada","skills":["math"]}', "person.json", {}))
        self.assertEqual(json_doc.metadata["json_type"], "object")
        self.assertEqual(json_doc.metadata["json_keys"], ["name", "skills"])

    def test_malformed_structured_document_fails_explicitly(self):
        parser = default_parser_registry()
        with self.assertRaises(ComponentError):
            parser.parse(Document("j", '{bad json', "bad.json", {}))
        with self.assertRaises(ComponentError):
            parser.parse(Document("c", 'no_header\n', "bad.csv", {}))

    def test_docx_ingestion_preserves_structural_metadata_when_dependency_available(self):
        try:
            from docx import Document as DocxDocument
        except ImportError:
            self.skipTest("python-docx optional dependency is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.docx"
            docx = DocxDocument()
            docx.add_paragraph("Unicode: café and 東京")
            table = docx.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Asset"
            table.cell(0, 1).text = "Status"
            docx.save(path)
            docs = list(LocalFileIngestor().ingest(path))
            self.assertEqual(len(docs), 1)
            self.assertIn("東京", docs[0].text)
            self.assertIn("Asset | Status", docs[0].text)
            self.assertEqual(docs[0].metadata["table_count"], 1)

    def test_pdf_parser_extracts_text_and_rejects_malformed_pdf(self):
        try:
            from reportlab.pdfgen import canvas
            import io
        except ImportError:
            self.skipTest("reportlab test fixture helper is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.pdf"
            output = io.BytesIO()
            pdf = canvas.Canvas(output)
            pdf.drawString(72, 720, "RCAG PDF extraction works")
            pdf.showPage()
            pdf.drawString(72, 720, "Second page marker test")
            pdf.save()
            path.write_bytes(output.getvalue())
            docs = list(LocalFileIngestor().ingest(path))
            self.assertEqual(len(docs), 1)
            self.assertIn("RCAG PDF extraction works", docs[0].text)
            self.assertEqual(docs[0].metadata["page_count"], 2)
            self.assertEqual(docs[0].metadata["page_numbers_with_text"], [1, 2])
            self.assertFalse(docs[0].metadata["ocr"])
            cleaned = TextCleaner().clean(docs[0])
            chunks = RecursiveChunker(chunk_size=500, overlap=0).chunk(cleaned)
            self.assertEqual(chunks[0].metadata["page_numbers"], [1, 2])
            bad = Path(tmp) / "bad.pdf"
            bad.write_bytes(b"not a pdf")
            with self.assertRaises(ComponentError):
                list(LocalFileIngestor().ingest(bad))



class ContextAndPipelineCacheTests(unittest.TestCase):
    def test_context_deduplicates_sources_and_respects_character_budget(self):
        from rcag.core import RetrievedChunk
        from rcag.retrieval import ContextAssembler
        first = RetrievedChunk("same", "d", "alpha beta gamma", 1.0, "a.txt", {})
        duplicate = RetrievedChunk("same", "d", "alpha beta gamma", 0.9, "a.txt", {})
        context, sources = ContextAssembler(max_chars=80).assemble([first, duplicate])
        self.assertEqual(len(sources), 1)
        self.assertIn("same", context)
        self.assertLessEqual(len(context), 80)

    def test_cache_is_opt_in_and_generation_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("cache generation identity check alpha beta", encoding="utf-8")
            config = RAGConfig(database_path=str(Path(tmp) / "index.sqlite"), cache_enabled=True)
            with RAGPipeline(config, generator=object()) as pipeline:
                pipeline.index(source)
                first = pipeline.retrieve("alpha")
                self.assertFalse(pipeline._last_retrieve_cache_hit)
                second = pipeline.retrieve("alpha")
                self.assertTrue(pipeline._last_retrieve_cache_hit)
                self.assertEqual([x.chunk_id for x in first], [x.chunk_id for x in second])

    def test_token_budget_requires_tokenizer_configuration(self):
        with self.assertRaises(Exception):
            RAGConfig(context_max_tokens=200).validate()


class OptionalVectorBackendTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("faiss") and importlib.util.find_spec("numpy"), "faiss-cpu optional dependency is not installed")
    def test_faiss_index_upsert_search_delete_and_reopen(self):
        from rcag.core import Chunk
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "vectors.faiss")
            chunks = [Chunk("c1", "d1", "alpha", 0, 5, {"source": "a.txt"}), Chunk("c2", "d2", "beta", 0, 4, {"source": "b.txt"})]
            store = FaissVectorStore(path, 2)
            store.replace_all(chunks, [[1.0, 0.0], [0.0, 1.0]])
            self.assertEqual(store.search([1.0, 0.0], top_k=1)[0].chunk_id, "c1")
            store.upsert([chunks[1]], [[0.8, 0.2]])
            self.assertEqual(store.search([1.0, 0.0], top_k=1)[0].chunk_id, "c1")
            store.close()
            reopened = FaissVectorStore(path, 2)
            try:
                self.assertEqual(reopened.count(), 2)
                reopened.delete(["c1"])
                self.assertEqual(reopened.count(), 1)
            finally:
                reopened.close()

    @unittest.skipUnless(importlib.util.find_spec("qdrant_client"), "qdrant-client optional dependency is not installed")
    def test_qdrant_embedded_upsert_filter_search_delete_and_reopen(self):
        from rcag.core import Chunk
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = str(Path(tmp) / "qdrant")
            chunks = [Chunk("c1", "d1", "alpha", 0, 5, {"source": "a.txt", "group": "x"}), Chunk("c2", "d2", "beta", 0, 4, {"source": "b.txt", "group": "y"})]
            store = QdrantVectorStore(path, 2, collection="test")
            store.replace_all(chunks, [[1.0, 0.0], [0.0, 1.0]])
            self.assertEqual(store.search([1.0, 0.0], 1)[0].chunk_id, "c1")
            self.assertEqual(store.search([0.9, 0.1], 2, {"group": "x"})[0].chunk_id, "c1")
            self.assertEqual(store.search([0.1, 0.9], 2, {"group": "y"})[0].chunk_id, "c2")
            store.close()
            reopened = QdrantVectorStore(path, 2, collection="test")
            try:
                self.assertEqual(reopened.count(), 2)
                reopened.delete(["c1"])
                self.assertEqual(reopened.count(), 1)
            finally:
                reopened.close()


class ProviderProtocolTests(unittest.TestCase):
    class EmbeddingHandler(BaseHTTPRequestHandler):
        seen = []
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            self.__class__.seen.append(payload)
            data = []
            for i, text in enumerate(payload["input"]):
                low = text.casefold()
                vector = [1.0 if "alpha" in low else 0.0, 1.0 if "beta" in low else 0.0, 1.0]
                data.append({"index": i, "embedding": vector})
            body = json.dumps({"data": data, "model": payload["model"], "usage": {"prompt_tokens": len(payload["input"]), "total_tokens": len(payload["input"])}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass

    def test_openai_compatible_embedding_protocol_against_local_http_fixture(self):
        server = HTTPServer(("127.0.0.1", 0), self.EmbeddingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            embedder = OpenAICompatibleEmbedder(f"http://127.0.0.1:{server.server_port}/v1", "fixture-model", timeout=2, batch_size=1)
            vectors = embedder.embed_batch(["alpha one", "beta two"])
            self.assertEqual(len(vectors), 2)
            self.assertEqual(len(vectors[0]), 3)
            self.assertEqual(vectors[0][0], 1.0)
            self.assertEqual(vectors[1][1], 1.0)
            self.assertEqual(self.EmbeddingHandler.seen[-1]["model"], "fixture-model")
            self.assertEqual(embedder.last_usage[-1]["total_tokens"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_provider_rejects_non_utf8_and_oversized_responses(self):
        from unittest import mock

        class RawHandler(BaseHTTPRequestHandler):
            body = b""
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(self.body)))
                self.end_headers()
                self.wfile.write(self.body)
            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), RawHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            generator = OpenAICompatibleGenerator(url, "fixture-model", timeout=2)
            embedder = OpenAICompatibleEmbedder(url, "fixture-model", timeout=2)
            RawHandler.body = b"\xff\xfe"
            with self.assertRaises(ComponentError):
                generator.generate("q", "c")
            with self.assertRaises(ComponentError):
                embedder.embed("alpha")
            RawHandler.body = json.dumps({"choices": [{"message": {"content": "ok"}}], "data": [{"index": 0, "embedding": [1.0]}]}).encode()
            with mock.patch("rcag.stages.generation.providers._MAX_PROVIDER_RESPONSE_BYTES", 8), \
                 mock.patch("rcag.stages.embedding.models._MAX_PROVIDER_RESPONSE_BYTES", 8):
                with self.assertRaises(ComponentError):
                    generator.generate("q", "c")
                with self.assertRaises(ComponentError):
                    embedder.embed("alpha")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_remote_embedding_index_reopens_with_same_configured_model(self):
        server = HTTPServer(("127.0.0.1", 0), self.EmbeddingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "docs"
                source.mkdir()
                (source / "a.txt").write_text("alpha telescope observatory", encoding="utf-8")
                config = RAGConfig(
                    database_path=str(Path(tmp) / "index.sqlite3"),
                    embedder_id="openai-compatible-embeddings",
                    embedder_config={"base_url": f"http://127.0.0.1:{server.server_port}/v1", "model": "fixture-model", "timeout": 2, "batch_size": 2},
                    retrieval_mode="hybrid",
                )
                with RAGPipeline(config, generator=object()) as pipeline:
                    pipeline.index(source)
                with RAGPipeline(config, generator=object()) as reopened:
                    reopened.load_index()
                    self.assertEqual(reopened.embedder.dimension, 3)
                    self.assertTrue(reopened.retrieve("alpha telescope"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_process_lock_rejects_second_indexer_for_same_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = RAGConfig(database_path=str(Path(tmp) / "db.sqlite"))
            with RAGPipeline(config, generator=object()) as first, RAGPipeline(config, generator=object()) as second:
                handle = first._acquire_process_lock()
                source = Path(tmp) / "docs"
                source.mkdir()
                (source / "a.txt").write_text("lock test document", encoding="utf-8")
                try:
                    with self.assertRaises(Exception):
                        second.index(source)
                finally:
                    first._release_process_lock(handle)


if __name__ == "__main__":
    unittest.main()
