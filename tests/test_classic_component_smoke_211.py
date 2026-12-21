"""Execution smoke tests for the legacy/classic component registry."""
from __future__ import annotations
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from rcag.core import Document, Chunk, RetrievedChunk
from rcag.contracts.stage_io import DocumentBatch, ChunkBatch, VectorBatch, RetrievalBatch, StageContext, StageInput
from rcag.registry import registry
from rcag.stage_adapters import ContractProcessor

EVIDENCE = [
    RetrievedChunk("c1", "d1", "Ada created the Analytical Engine.", 0.9, "facts.md", {"source": "facts.md"}),
    RetrievedChunk("c2", "d1", "Paris is the capital of France.", 0.7, "facts.md", {"source": "facts.md"}),
]
DOC = Document("d1", "Ada created the Analytical Engine. Paris is the capital of France. Ada designed early computing machines.", "facts.md", {"tenant": "test"})
CHUNKS = [Chunk("c1", "d1", "Ada created the Analytical Engine.", 0, 34, {"source": "facts.md"}),
          Chunk("c2", "d1", "Paris is the capital of France.", 35, 66, {"source": "facts.md"})]


class _ProviderHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        if self.path.endswith("/embeddings"):
            data = [{"index": i, "embedding": [1.0, float(i + 1), 0.5]} for i, _ in enumerate(payload["input"])]
            response = {"data": data, "usage": {"prompt_tokens": len(data), "total_tokens": len(data)}}
        elif self.path.endswith("/chat/completions"):
            response = {"choices": [{"message": {"content": "Ada created the Analytical Engine."}}],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6}}
        else:
            self.send_response(404); self.end_headers(); return
        raw = json.dumps(response).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)


@pytest.fixture(scope="module")
def provider_url():
    server = HTTPServer(("127.0.0.1", 0), _ProviderHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)


def test_classic_component_registry_has_all_twenty_components_and_explicit_contracts():
    descriptions = registry.describe()
    assert len(descriptions) == 20
    assert {item["component_id"] for item in descriptions} == {
        "bm25", "cross-encoder", "default", "default-parsers", "dense", "faiss", "hierarchical", "hybrid",
        "lexical", "local-files", "normalize-query", "openai-compatible", "openai-compatible-embeddings",
        "qdrant", "recursive", "sentence-transformers", "source-metadata", "sqlite", "text-cleaner", "tfidf"
    }
    assert all(item["input_contract"] and item["output_contract"] for item in descriptions if item["stage_id"])


def test_classic_ingestion_parsing_cleaning_metadata_and_chunking_execute(tmp_path):
    source = tmp_path / "facts.md"
    source.write_text(DOC.text, encoding="utf-8")
    ingestor = registry.create("local-files", "ingestor", max_file_bytes=100_000)
    docs = list(ingestor.ingest(str(source)))
    assert docs and docs[0].text
    parser = registry.create("default-parsers", "parser")
    parsed = parser.parse(docs[0])
    assert isinstance(parsed, Document)
    cleaner = registry.create("text-cleaner", "cleaner", unicode_form="NFKC", remove_boilerplate=False)
    cleaned = cleaner.clean(parsed)
    assert isinstance(cleaned, Document)
    metadata = registry.create("source-metadata", "metadata_enricher").enrich(cleaned)
    assert isinstance(metadata.metadata, dict)
    recursive = registry.create("recursive", "chunker", chunk_size=40, overlap=2)
    hierarchical = registry.create("hierarchical", "chunker", parent_chunk_size=80, child_chunk_size=30, overlap=0)
    assert recursive.chunk(metadata)
    assert hierarchical.chunk(metadata)


def test_classic_tfidf_sqlite_and_bm25_index_execute(tmp_path):
    embedder = registry.create("tfidf", "embedder", max_features=128)
    embedder.fit([chunk.text for chunk in CHUNKS])
    vectors = embedder.embed_batch([chunk.text for chunk in CHUNKS])
    assert len(vectors) == len(CHUNKS) and all(vectors)
    store = registry.create("sqlite", "vector_store", path=str(tmp_path / "vectors.sqlite3"), vector_dim=len(vectors[0]))
    store.upsert(CHUNKS, vectors)
    query_vector = embedder.embed_batch(["Ada Analytical Engine"])[0]
    assert store.search(query_vector, top_k=2)
    store.close()
    sparse = registry.create("bm25", "sparse_index", path=str(tmp_path / "bm25.sqlite3"))
    sparse.upsert(CHUNKS)
    assert sparse.search("Analytical Engine", top_k=2)
    sparse.close()


def test_classic_retrieval_reranking_and_context_assembly_execute():
    dense = registry.create("dense", "retrieval_strategy")
    hybrid = registry.create("hybrid", "retrieval_strategy", rrf_k=60)
    assert dense.combine(EVIDENCE, top_k=2, candidate_k=2)
    assert hybrid.combine(EVIDENCE, EVIDENCE, top_k=2, candidate_k=2)
    lexical = registry.create("lexical", "reranker", query_weight=1.0)
    assert lexical.rerank("Ada created engine", EVIDENCE)
    assembler = registry.create("default", "context_assembler", max_chars=1000, separator="\n\n")
    processor = ContractProcessor("context_assembler", assembler)
    result = processor.process(StageInput(RetrievalBatch("What did Ada create?", tuple(EVIDENCE)), StageContext("p", "e", "assemble")))
    assert result.value.query == "What did Ada create?"
    assert result.value.sources and "Ada" in result.value.context
    transformer = registry.create("normalize-query", "query_transformer")
    assert transformer.transform("  What   is RCAG?  ") == "What is RCAG?"


def test_classic_openai_compatible_embedding_and_generation_use_real_http_transport(provider_url):
    embedder = registry.create("openai-compatible-embeddings", "embedder", base_url=provider_url,
                               model="fixture-embedder", timeout=2.0, batch_size=2)
    embedder.fit([chunk.text for chunk in CHUNKS])
    vectors = embedder.embed_batch([chunk.text for chunk in CHUNKS])
    assert len(vectors) == 2 and len(vectors[0]) == 3
    assert embedder.last_usage[0]["total_tokens"] == 2
    generator = registry.create("openai-compatible", "generator", base_url=provider_url,
        model="fixture-generator", timeout=2.0, temperature=0.0, max_tokens=32,
        system_prompt="Answer from context only.", allow_private_endpoint=True)
    answer = generator.generate("What did Ada create?", "Ada created the Analytical Engine.")
    assert answer == "Ada created the Analytical Engine."
    assert generator.last_usage["total_tokens"] == 6


@pytest.mark.parametrize("component_id,component_type,config", [
    ("sentence-transformers", "embedder", {"model_name": "local-test-model", "device": "cpu"}),
    ("cross-encoder", "reranker", {"model_name": "local-test-model", "device": "cpu", "batch_size": 2}),
    ("faiss", "vector_store", {"path": "unused.faiss", "vector_dim": 3}),
    ("qdrant", "vector_store", {"path": "unused", "vector_dim": 3, "collection": "rcag-test"}),
])
def test_classic_optional_components_are_explicitly_blocked_when_dependencies_missing(component_id, component_type, config, monkeypatch):
    import builtins
    spec = registry.spec(component_id)
    dependency = spec.optional_dependency
    real_import = builtins.__import__

    def missing_dependency(name, *args, **kwargs):
        if name == dependency:
            raise ImportError(f"simulated missing optional dependency {dependency}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_dependency)
    with pytest.raises(Exception, match="optional dependency|requires the 'sentence-transformers'|requires the 'faiss-cpu'|requires the 'qdrant-client'"):
        registry.create(component_id, component_type, **config)
