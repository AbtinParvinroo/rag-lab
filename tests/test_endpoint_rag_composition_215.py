"""End-to-end composition of connected RAG stages over HTTP endpoints."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.index_handles import IndexRegistry
from rcag.observability import ExecutionLogger
from rcag.retrieval import ContextAssembler
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.stage_catalog import standard_catalog
from rcag.stages.generation.providers import OpenAICompatibleGenerator
from rcag.transport.remote_stage_server import make_remote_stage_handler

TOKEN_ENV = "RCAG_ENDPOINT_E2E_TOKEN"
TOKEN = "endpoint-e2e-secret-token-1234567890"
FACT = "Ada Lovelace created notes about the Analytical Engine."
CORPUS_TEXT = (
    FACT
    + " The endpoint composition corpus contains this verified fact for retrieval."
    + " This sentence makes the document self-contained."
)
QUESTION = "What did Ada Lovelace create?"
ANSWER = "Ada Lovelace created notes about the Analytical Engine."
METHODS = [
    "input/external",
    "ingestion/local-files",
    "parsing/default",
    "cleaning/text-cleaner",
    "chunking/recursive",
    "embedding/feature-hashing",
    "indexing/vector-batch",
    "input/query",
    "query_transformation/normalize-query",
    "adapter/query-text",
    "retrieval/index-handle",
    "context_assembly/rag",
    "generation/rag",
]


class _FixtureLLM(BaseHTTPRequestHandler):
    hits: list[tuple[str, dict]] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        prompt = body["messages"][-1]["content"]
        self.__class__.hits.append((self.path, body))
        answer = ANSWER if "Analytical Engine" in prompt else "I do not know."
        payload = json.dumps({
            "choices": [{"message": {"content": answer}}],
            "usage": {"total_tokens": 5},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_connected_rag_methods_compose_over_remote_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    _FixtureLLM.hits = []
    llm = ThreadingHTTPServer(("127.0.0.1", 0), _FixtureLLM)
    llm_thread = threading.Thread(target=llm.serve_forever, daemon=True)
    llm_thread.start()
    llm_url = f"http://127.0.0.1:{llm.server_address[1]}/v1"

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "facts.txt").write_text(CORPUS_TEXT, encoding="utf-8")
    index_path = tmp_path / "index.sqlite3"

    registry = IndexRegistry()
    generator = OpenAICompatibleGenerator(
        llm_url, "fixture-llm", temperature=0.0, max_tokens=64
    )
    rag = SimpleNamespace(
        context_assembler=ContextAssembler(max_chars=4000),
        generator=generator,
        config=SimpleNamespace(vector_store_id="sqlite", metadata_filter=None),
        embedder=None,
        _active_generation="endpoint-e2e",
    )

    def context_factory(stage_method_id, trace_id, payload):
        return SimpleNamespace(
            execution_id=trace_id,
            stage_id=stage_method_id,
            rag=rag,
            inputs=payload["inputs"],
            index_registry=registry,
            owner_id="endpoint-e2e-owner",
            agent=None,
            cancel_event=None,
        )

    catalog = standard_catalog()
    handler = make_remote_stage_handler(
        catalog,
        stage_method_ids=METHODS,
        token_env=TOKEN_ENV,
        context_factory=context_factory,
        idempotency_db_path=str(tmp_path / "idempotency.sqlite3"),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/stages/invoke"
    endpoint = {
        "url": url,
        "token_env": TOKEN_ENV,
        "timeout_seconds": 10.0,
        "max_request_bytes": 1024 * 1024,
        "max_response_bytes": 1024 * 1024,
        "allow_insecure_local": True,
    }

    stages = [
        {"id": "corpus", "type": "input", "method": "external",
         "config": {"key": "corpus_path"}, "endpoint": endpoint},
        {"id": "ingest", "type": "ingestion", "method": "local-files",
         "config": {"max_file_bytes": 100000}, "endpoint": endpoint},
        {"id": "parse", "type": "parsing", "method": "default", "endpoint": endpoint},
        {"id": "clean", "type": "cleaning", "method": "text-cleaner",
         "config": {"unicode_form": "NFKC", "remove_boilerplate": False}, "endpoint": endpoint},
        {"id": "chunk", "type": "chunking", "method": "recursive",
         "config": {"chunk_size": 300, "overlap": 0}, "endpoint": endpoint},
        {"id": "embed", "type": "embedding", "method": "feature-hashing",
         "config": {"dimensions": 128}, "endpoint": endpoint},
        {"id": "index", "type": "indexing", "method": "vector-batch",
         "config": {"path": str(index_path), "embedding_method": "feature-hashing",
                    "dimensions": 128, "top_k": 3}, "endpoint": endpoint},
        {"id": "question", "type": "input", "method": "query",
         "config": {"key": "question", "top_k": 3}, "endpoint": endpoint},
        {"id": "normalize_query", "type": "query_transformation", "method": "normalize-query",
         "endpoint": endpoint},
        {"id": "query_text", "type": "adapter", "method": "query-text", "endpoint": endpoint},
        {"id": "retrieve", "type": "retrieval", "method": "index-handle", "endpoint": endpoint},
        {"id": "context", "type": "context_assembly", "method": "rag", "endpoint": endpoint},
        {"id": "generate", "type": "generation", "method": "rag", "endpoint": endpoint},
    ]
    connections = [
        {"from": "corpus.value", "to": "ingest.path"},
        {"from": "ingest.documents", "to": "parse.documents"},
        {"from": "parse.documents", "to": "clean.documents"},
        {"from": "clean.documents", "to": "chunk.documents"},
        {"from": "chunk.chunks", "to": "embed.chunks"},
        {"from": "chunk.chunks", "to": "index.chunks"},
        {"from": "embed.vectors", "to": "index.vectors"},
        {"from": "question.query", "to": "normalize_query.query"},
        {"from": "normalize_query.query", "to": "query_text.query"},
        {"from": "query_text.value", "to": "retrieve.query"},
        {"from": "index.handle", "to": "retrieve.handle"},
        {"from": "retrieve.evidence", "to": "context.evidence"},
        {"from": "query_text.value", "to": "generate.query"},
        {"from": "context.context", "to": "generate.context"},
    ]
    raw = {
        "schema_version": "2",
        "pipeline": {
            "id": "endpoint_text_rag",
            "config": {
                "max_workers": 1,
                "fail_fast": True,
                "transport": {"mode": "endpoint"},
            },
        },
        "stages": stages,
        "connections": connections,
        "outputs": [
            {"from": "retrieve.evidence", "name": "evidence"},
            {"from": "context.context", "name": "context"},
            {"from": "generate.answer", "name": "answer"},
        ],
    }
    events = []
    try:
        compiled = compile_graph_definition(raw)
        result = GraphRuntime(
            compiled, logger=ExecutionLogger(sink=events.append)
        ).run({"corpus_path": str(corpus), "question": QUESTION})

        assert result.status == "succeeded", result.diagnostics
        assert result.outputs["answer"] == ANSWER
        evidence = result.outputs["evidence"]
        assert evidence and any("Analytical Engine" in item.text for item in evidence)
        assert "Analytical Engine" in result.outputs["context"]["text"]
        assert index_path.exists()
        assert (tmp_path / "idempotency.sqlite3").exists()

        finished = [event for event in events if event.get("event") == "remote_stage_finished"]
        assert len(finished) == len(METHODS)
        assert {event.get("method_id") for event in finished} == set(METHODS)
        assert all(event.get("transport") == "http_endpoint" for event in finished)
        assert all(event.get("trace_id") for event in finished)
        assert _FixtureLLM.hits
        assert _FixtureLLM.hits[0][0] == "/v1/chat/completions"
        assert any(
            "Analytical Engine" in body["messages"][-1]["content"]
            for _, body in _FixtureLLM.hits
        )
    finally:
        registry.close()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=3)
        llm.shutdown()
        llm.server_close()
        llm_thread.join(timeout=3)
