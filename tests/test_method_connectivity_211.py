"""Regression tests for complete typed Stage connectivity in RCAG 2.11.0."""
from __future__ import annotations
import json
import os
import subprocess
import sys
import threading
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from rcag.core import Document, Chunk, RetrievedChunk, ConfigurationError
from rcag.contracts.stage_io import (DocumentBatch, ChunkBatch, VectorBatch, QueryInput,
    RetrievalBatch, GenerationInput, GenerationOutput, ImageRecord, ImageBatch,
    BlobRecord, BlobBatch, TableBatch)
from rcag.contracts.dynamic import PortContract
from rcag.index_handles import IndexRegistry
from rcag.stage_catalog import standard_catalog, load_builtin_definitions
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.compiler.dag_artifact import build_graph_artifact
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.runtime.pipeline_runner import PipelineRunner
from rcag.source_export import export_source
from rcag.transport import SafeJSONCodec, RemoteStageClient, make_remote_stage_handler


class FakeEmbedder:
    model_name = "fixture"
    def fit(self, texts): self.texts = list(texts); return self
    def embed_batch(self, texts):
        return [[float("ada" in str(text).casefold()), float("paris" in str(text).casefold()),
                 float("retrieval" in str(text).casefold()), 0.1] for text in texts]

class FakeGenerator:
    model = "fixture"
    last_usage = None
    def generate(self, query, context): return f"{query}: {context}"
    def generate_prompt(self, prompt): return f"generated: {prompt}"

class FakeSparse:
    def __init__(self, evidence): self.evidence = evidence
    def search(self, query, top_k=10, metadata_filter=None): return self.evidence[:top_k]

class FakeRag:
    def __init__(self):
        self.embedder = FakeEmbedder()
        self.generator = FakeGenerator()
        self.evidence = [RetrievedChunk("c1", "d1", "Ada created the Analytical Engine.", 0.9, "facts.md", {"source": "facts.md"})]
        self.sparse_index = FakeSparse(self.evidence)
        self.context_assembler = SimpleNamespace(assemble=lambda items: ("\n".join(x.text for x in items), list(items)))
        self.config = SimpleNamespace(vector_store_id="sqlite", metadata_filter=None)
        self._active_generation = "g1"
    def retrieve(self, query): return list(self.evidence)
    def index(self, path): self._active_generation = "g1"


def _vector_pipeline(tmp_path, *, transport="in_process"):
    corpus = tmp_path / "corpus"
    corpus.mkdir(exist_ok=True)
    (corpus / "facts.md").write_text("Ada created the Analytical Engine.\n\nParis is the capital of France.", encoding="utf-8")
    return {
        "schema_version": "2",
        "pipeline": {"id": "vector_batch_e2e", "config": {"max_workers": 1,
            "transport": {"mode": transport, "inline_threshold_bytes": 128, "max_payload_bytes": 2_000_000}}},
        "stages": [
            {"id": "path", "type": "literal", "method": "value", "config": {"value": str(corpus)}},
            {"id": "ingest", "type": "ingestion", "method": "local-files", "config": {"max_file_bytes": 100000}},
            {"id": "chunk", "type": "chunking", "method": "recursive", "config": {"chunk_size": 80, "overlap": 0}},
            {"id": "embed", "type": "embedding", "method": "feature-hashing", "config": {"dimensions": 64}},
            {"id": "index", "type": "indexing", "method": "vector-batch", "config": {
                "path": str(tmp_path / "vectors.sqlite3"), "embedding_method": "feature-hashing", "dimensions": 64, "top_k": 3}},
            {"id": "query", "type": "input", "method": "query", "config": {"key": "question", "top_k": 3}},
            {"id": "query_text", "type": "adapter", "method": "query-text", "config": {}},
            {"id": "retrieve", "type": "retrieval", "method": "index-handle", "config": {}},
            {"id": "batch", "type": "adapter", "method": "retrieval-batch", "config": {}},
            {"id": "assemble", "type": "context_assembly", "method": "default", "config": {"max_chars": 1000, "separator": "\n\n"}},
        ],
        "connections": [
            {"from": "path.value", "to": "ingest.path"},
            {"from": "ingest.documents", "to": "chunk.documents"},
            {"from": "chunk.chunks", "to": "embed.chunks"},
            {"from": "chunk.chunks", "to": "index.chunks"},
            {"from": "embed.vectors", "to": "index.vectors"},
            {"from": "query.query", "to": "query_text.query"},
            {"from": "query_text.value", "to": "retrieve.query"},
            {"from": "index.handle", "to": "retrieve.handle"},
            {"from": "query.query", "to": "batch.query"},
            {"from": "retrieve.evidence", "to": "batch.evidence"},
            {"from": "batch.items", "to": "assemble.items"},
        ],
        "outputs": [
            {"from": "retrieve.evidence", "name": "evidence"},
            {"from": "assemble.input", "name": "generation_input"},
        ],
    }


def test_catalog_has_processor_schema_and_io_for_every_registered_method():
    catalog = standard_catalog()
    definitions = load_builtin_definitions()
    assert len(catalog.methods()) == 86
    assert set(definitions) == {f"{spec.stage_type}/{spec.method}" for spec in catalog.methods()}
    for spec in catalog.methods():
        assert callable(spec.processor), f"missing processor: {spec.stage_type}/{spec.method}"
        assert spec.outputs, f"missing output IO: {spec.stage_type}/{spec.method}"
        for port, contract in (*spec.inputs.items(), *spec.outputs.items()):
            assert port.isidentifier()
            assert contract.kind


def test_every_consumed_contract_kind_has_a_registered_producer_and_all_methods_can_be_endpoint_allowlisted(monkeypatch):
    catalog = standard_catalog()
    produced = {contract.kind for spec in catalog.methods() for contract in spec.outputs.values()}
    consumed = {contract.kind for spec in catalog.methods() for contract in spec.inputs.values()}
    assert consumed <= produced
    monkeypatch.setenv("RCAG_TEST_STAGE_TOKEN", "endpoint-test-token")
    all_ids = [f"{spec.stage_type}/{spec.method}" for spec in catalog.methods()]
    handler = make_remote_stage_handler(catalog, stage_method_ids=all_ids, token_env="RCAG_TEST_STAGE_TOKEN")
    assert callable(handler)
    assert len(all_ids) == 86


def test_external_index_handle_input_checks_type_and_returns_same_handle():
    from types import SimpleNamespace
    from rcag.index_handles import IndexHandle
    handle = IndexHandle("a" * 48, "sqlite", "g1")
    spec = standard_catalog().get(("input", "index-handle"))
    result = spec.processor({}, {"key": "handle"}, SimpleNamespace(inputs={"handle": handle}, stage_id="handle_input"))
    assert result == {"handle": handle}


@pytest.mark.parametrize("transport", ["in_process", "json", "artifact", "auto"])
def test_chunk_embed_vector_index_retrieve_chain_executes_with_all_transports(tmp_path, transport):
    compiled = compile_graph_definition(_vector_pipeline(tmp_path, transport=transport))
    registry = IndexRegistry()
    result = GraphRuntime(compiled, rag=FakeRag(), index_registry=registry,
                          user_id="single-user", transfer_root=str(tmp_path / "transfer")).run({
                              "question": "What did Ada create?"})
    assert result.status == "succeeded", result.diagnostics
    assert result.outputs["evidence"]
    assert "Ada" in result.outputs["evidence"][0].text
    assert isinstance(result.outputs["generation_input"], GenerationInput)
    assert result.outputs["generation_input"].query == "What did Ada create?"
    assert result.diagnostics["errors"] == {}
    if transport in {"artifact", "auto"}:
        assert not list((tmp_path / "transfer").glob("*/"))


def test_vector_batch_index_rejects_mismatched_ids_and_invalid_limits(tmp_path):
    from types import SimpleNamespace
    from rcag.core import ComponentError
    from rcag.contracts.stage_io import ChunkBatch, VectorBatch
    from rcag.index_handles import IndexRegistry
    from rcag.stages.indexing.processors import _index_vector_batch
    chunks = ChunkBatch((Chunk("c1", "d1", "Ada created an engine.", 0, 22),))
    vectors = VectorBatch(("different-id",), (tuple([1.0] + [0.0] * 15),))
    ctx = SimpleNamespace(index_registry=IndexRegistry(), owner_id="owner", stage_id="index", rag=None)
    cfg = {"path": str(tmp_path / "vectors.sqlite3"), "embedding_method": "feature-hashing", "dimensions": 16}
    with pytest.raises(ComponentError, match="IDs must match"):
        _index_vector_batch({"chunks": chunks, "vectors": vectors}, cfg, ctx)
    with pytest.raises(ConfigurationError, match="top_k"):
        _index_vector_batch({"chunks": ChunkBatch((Chunk("c1", "d1", "Ada created an engine.", 0, 22),)),
                             "vectors": VectorBatch(("c1",), (tuple([1.0] + [0.0] * 15),))},
                            cfg | {"top_k": 0}, ctx)


def test_rag_handle_artifact_receives_registry_and_owner_context(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "fact.txt").write_text("Ada created the Analytical Engine. " * 3, encoding="utf-8")
    plan = {
        "schema_version": "2", "pipeline": {"id": "rag_handle_artifact", "config": {"max_workers": 1}},
        "stages": [
            {"id": "path", "type": "literal", "method": "value", "config": {"value": str(docs)}},
            {"id": "query", "type": "input", "method": "external", "config": {"key": "query"}},
            {"id": "index", "type": "indexing", "method": "rag-handle", "config": {}},
            {"id": "retrieve", "type": "retrieval", "method": "index-handle", "config": {}},
        ],
        "connections": [
            {"from": "path.value", "to": "index.path"},
            {"from": "index.handle", "to": "retrieve.handle"},
            {"from": "query.value", "to": "retrieve.query"},
        ], "outputs": [{"from": "retrieve.evidence", "name": "evidence"},
                       {"from": "index.handle", "name": "handle"}],
    }
    compiled = compile_graph_definition(plan)
    artifact = tmp_path / "artifact"
    build_graph_artifact(compiled, artifact)
    runner = PipelineRunner(artifact)
    result = runner.run({"query": "Ada"}, rag=FakeRag())
    assert result.status == "succeeded", result.diagnostics
    assert result.outputs["evidence"]
    assert runner._local_index_registry.resolve(result.outputs["handle"], owner="local-user")


def test_context_assembly_and_generation_ports_are_chainable(monkeypatch, tmp_path):
    import importlib
    registry_module = importlib.import_module("rcag.registry")
    original = registry_module.registry.create
    def fake_create(component_id, component_type, **config):
        if component_type == "generator" and component_id == "openai-compatible": return FakeGenerator()
        return original(component_id, component_type, **config)
    monkeypatch.setattr(registry_module.registry, "create", fake_create)
    evidence = [RetrievedChunk("c1", "d1", "Ada created the Analytical Engine.", 0.9, "facts.md")]
    from rcag.contracts.stage_io import RetrievalBatch
    from rcag.stages.context_assembly.processors import _component_default_context_assembler
    from rcag.stages.generation.processors import _component_openai_compatible_generator
    ctx = SimpleNamespace(stage_id="assemble", execution_id="e1", rag=FakeRag(), inputs={}, index_registry=None, owner_id=None, agent=None, cancel_event=None)
    assembled = _component_default_context_assembler({"items": RetrievalBatch("What did Ada create?", tuple(evidence))}, {"max_chars": 1000, "separator": "\n\n"}, ctx)
    assert isinstance(assembled["input"], GenerationInput)
    generated = _component_openai_compatible_generator({"input": assembled["input"]}, {
        "base_url": "http://127.0.0.1:12345/v1", "model": "fixture", "timeout": 1.0,
        "max_tokens": 64, "temperature": 0.0}, ctx)
    assert isinstance(generated["result"], GenerationOutput)
    assert "Ada" in generated["result"].text


def test_remote_endpoint_accepts_named_inputs_for_query_source(monkeypatch):
    monkeypatch.setenv("RCAG_TEST_STAGE_TOKEN", "test-secret")
    catalog = standard_catalog()
    handler = make_remote_stage_handler(catalog, stage_method_ids=["input/query"], token_env="RCAG_TEST_STAGE_TOKEN")
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = RemoteStageClient(f"http://127.0.0.1:{server.server_port}/v1/stages/invoke",
            expected_outputs={"query": PortContract("QueryInput")}, token_env="RCAG_TEST_STAGE_TOKEN",
            allow_insecure_local=True)
        result = client.invoke("input/query", inputs={"question": "What did Ada create?"},
            config={"key": "question", "top_k": 3}, trace_id="query-source-test")
        assert isinstance(result["query"], QueryInput)
        assert result["query"].query == "What did Ada create?"
        assert result["query"].top_k == 3
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)


def test_all_contract_types_round_trip_through_remote_wire_codec():
    codec = SafeJSONCodec()
    sample = {
        "Text": "text", "Evidence": (RetrievedChunk("c", "d", "text", 0.8, "s.md"),),
        "Context": {"text": "context", "evidence": (RetrievedChunk("c", "d", "text", 0.8, "s.md"),)},
        "AgentResult": __import__("rcag.agent", fromlist=["AgentResult"]).AgentResult("succeeded", "done", [], 0, 0.1),
        "JsonObject": {"ok": True}, "DocumentBatch": DocumentBatch((Document("d", "text", "s.md"),)),
        "ChunkBatch": ChunkBatch((Chunk("c", "d", "text", 0, 4),)),
        "VectorBatch": VectorBatch(("c",), ((0.1, 0.2),), ({"source": "s.md"},)),
        "IndexHandle": __import__("rcag.index_handles", fromlist=["IndexHandle"]).IndexHandle("a"*48, "sqlite", "g1"),
        "QueryInput": QueryInput("question"),
        "RetrievalBatch": RetrievalBatch("question", (RetrievedChunk("c", "d", "text", 0.8, "s.md"),)),
        "GenerationInput": GenerationInput("question", "context", ({"chunk_id": "c"},)),
        "GenerationOutput": GenerationOutput("answer", {"total_tokens": 1}),
        "ImageBatch": ImageBatch((ImageRecord("i1", "d1", "s.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, "image/png", 2, 3),)),
        "BlobBatch": BlobBatch((BlobRecord("b1", "s.bin", "s.bin", "application/octet-stream", b"\x00\x01\x02"),)),
        "TableBatch": TableBatch(("name", "score"), (("ada", 1.5), ("grace", None)), "t.csv", {"rows": 2}),
    }
    catalog = standard_catalog()
    kinds = {contract.kind for spec in catalog.methods() for contract in (*spec.inputs.values(), *spec.outputs.values())}
    assert kinds.issubset(sample)
    for kind in kinds:
        restored = codec.loads(codec.dumps(sample[kind]))
        assert type(restored) is type(sample[kind]), kind


def test_stage_source_zip_is_installable_project_and_has_method_contract_manifest(tmp_path):
    archive = tmp_path / "stage-source.zip"
    export_source(["input/query", "adapter/retrieval-batch", "indexing/vector-batch"], archive)
    with ZipFile(archive) as z:
        names = set(z.namelist())
        assert {"pyproject.toml", "README.md", "requirements.txt", "requirements-optional.txt", "export_manifest.json", "tests/test_export_contracts.py"}.issubset(names)
        manifest = json.loads(z.read("export_manifest.json"))
        assert set(manifest["stage_methods"]) == {"input/query", "adapter/retrieval-batch", "indexing/vector-batch"}
        for name, digest in manifest["files"].items():
            import hashlib
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
        z.extractall(tmp_path / "source")
    source = tmp_path / "source"
    # Build/install in isolation without network or optional integrations.
    installed = tmp_path / "installed"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "--target", str(installed), "."], cwd=source,
                   check=True, timeout=60, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    env = {**os.environ, "PYTHONPATH": str(installed)}
    subprocess.run([sys.executable, "-c", "from rcag.stage_catalog import standard_catalog; assert len(standard_catalog().methods()) == 86"],
                   cwd=tmp_path, env=env, check=True, timeout=30, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # The exported smoke-test file is included and its contract assertions are
    # equivalent to the catalog checks above; run it separately in release CI.
    assert (source / "tests" / "test_export_contracts.py").is_file()
