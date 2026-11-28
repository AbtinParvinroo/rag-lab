"""Deterministic end-to-end text RAG acceptance tests for DAG and Classic APIs.

These tests use the real RCAG ingestion, parsing, cleaning, chunking, feature-hashing,
SQLite vector index, query embedding, retrieval, context assembly and typed runtime.
Only the final text generator is a deterministic test double; no external model/API is
used, so retrieval and data transfer are tested without network dependencies.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from rcag.classic_methods import ClassicMethodPipeline
from rcag.compiler.dag_artifact import build_graph_artifact
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.index_handles import IndexRegistry
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.runtime.pipeline_runner import PipelineRunner


FACT = "Ada Lovelace created notes about the Analytical Engine."
CORPUS_TEXT = (
    FACT + " The test corpus contains this verified fact for retrieval. "
    "This sentence exists to make the indexed document self-contained."
)
QUESTION = "What did Ada Lovelace create?"


class DeterministicGenerator:
    """Test double only for generation; retrieval/indexing remain real."""
    def generate(self, query: str, context: str) -> str:
        assert query.strip()
        assert context.strip()
        return f"ANSWER: {context}"


class DeterministicContextAssembler:
    def assemble(self, evidence):
        items = list(evidence)
        return "\n\n".join(item.text for item in items), items


class E2ERagContext:
    def __init__(self):
        self.generator = DeterministicGenerator()
        self.context_assembler = DeterministicContextAssembler()
        self.config = SimpleNamespace(vector_store_id="sqlite", metadata_filter=None)
        self.embedder = None
        self._active_generation = "e2e-test-generation"

    def index(self, path):
        # vector-batch indexing is used by this test; this method exists only to
        # satisfy the injected context interface for stages that require it.
        self._active_generation = "e2e-test-generation"

    def retrieve(self, query):
        raise AssertionError("This E2E test must retrieve from the actual SQLite vector handle")


def _stages(index_path: Path):
    return [
        {"id": "corpus", "type": "input", "method": "external", "config": {"key": "corpus_path"}},
        {"id": "ingest", "type": "ingestion", "method": "local-files", "config": {"max_file_bytes": 100000}},
        {"id": "parse", "type": "parsing", "method": "default"},
        {"id": "clean", "type": "cleaning", "method": "text-cleaner", "config": {"unicode_form": "NFKC", "remove_boilerplate": False}},
        {"id": "chunk", "type": "chunking", "method": "recursive", "config": {"chunk_size": 300, "overlap": 0}},
        {"id": "embed", "type": "embedding", "method": "feature-hashing", "config": {"dimensions": 128}},
        {"id": "index", "type": "indexing", "method": "vector-batch", "config": {"path": str(index_path), "embedding_method": "feature-hashing", "dimensions": 128, "top_k": 3}},
        {"id": "question", "type": "input", "method": "query", "config": {"key": "question", "top_k": 3}},
        {"id": "normalize_query", "type": "query_transformation", "method": "normalize-query"},
        {"id": "query_text", "type": "adapter", "method": "query-text"},
        {"id": "retrieve", "type": "retrieval", "method": "index-handle"},
        {"id": "context", "type": "context_assembly", "method": "rag"},
        {"id": "generate", "type": "generation", "method": "rag"},
    ]


def _connections():
    return [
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


def _dag_definition(index_path: Path, transport: str):
    return {
        "schema_version": "2",
        "pipeline": {"id": "text_rag_e2e", "config": {"max_workers": 1, "fail_fast": True,
            "transport": {"mode": transport, "inline_threshold_bytes": 128, "max_payload_bytes": 2_000_000}}},
        "stages": _stages(index_path),
        "connections": _connections(),
        "outputs": [
            {"from": "retrieve.evidence", "name": "evidence"},
            {"from": "context.context", "name": "context"},
            {"from": "generate.answer", "name": "answer"},
        ],
    }


def _prepare_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "facts.txt").write_text(CORPUS_TEXT, encoding="utf-8")
    return corpus


def _assert_e2e_result(result):
    assert result.status == "succeeded", getattr(result, "diagnostics", None)
    assert result.diagnostics.get("errors") == {}
    assert result.outputs["evidence"], "retrieval returned no evidence from the SQLite index"
    retrieved_text = "\n".join(item.text for item in result.outputs["evidence"])
    assert "Analytical Engine" in retrieved_text
    assert result.outputs["context"]["text"].strip()
    assert "Analytical Engine" in result.outputs["answer"]
    assert result.outputs["answer"].startswith("ANSWER:")


@pytest.mark.parametrize("transport", ["in_process", "json", "artifact", "auto"])
def test_full_text_rag_dag_uses_real_sqlite_retrieval(tmp_path, transport):
    corpus = _prepare_corpus(tmp_path)
    compiled = compile_graph_definition(_dag_definition(tmp_path / "index.sqlite3", transport))
    registry = IndexRegistry()
    try:
        result = GraphRuntime(compiled, rag=E2ERagContext(), index_registry=registry,
                              user_id="e2e-user", transfer_root=str(tmp_path / "transfers")).run({
                                  "corpus_path": str(corpus), "question": QUESTION,
                              })
        _assert_e2e_result(result)
        assert (tmp_path / "index.sqlite3").exists()
        if transport in {"artifact", "auto"}:
            assert not list((tmp_path / "transfers").glob("*/"))
    finally:
        registry.close()


@pytest.mark.parametrize("transport", ["in_process", "json", "artifact", "auto"])
def test_full_text_rag_classic_api_uses_real_sqlite_retrieval(tmp_path, transport):
    corpus = _prepare_corpus(tmp_path)
    stages = _stages(tmp_path / "index.sqlite3")
    # Classic auto-wiring follows exact typed IO contracts. The path is the only
    # explicit binding because it comes from an external runtime input.
    stages = [stage for stage in stages if stage["id"] != "corpus"]
    pipeline = ClassicMethodPipeline(
        stages,
        bindings={"ingest.path": "corpus_path"},
        outputs={"evidence": "retrieve.evidence", "context": "context.context", "answer": "generate.answer"},
        transport={"mode": transport, "inline_threshold_bytes": 128, "max_payload_bytes": 2_000_000},
    )
    registry = IndexRegistry()
    try:
        result = pipeline.run({"corpus_path": str(corpus), "question": QUESTION},
                              rag=E2ERagContext(), index_registry=registry,
                              user_id="e2e-user", transfer_root=str(tmp_path / "transfers"))
        _assert_e2e_result(result)
        assert (tmp_path / "index.sqlite3").exists()
        if transport in {"artifact", "auto"}:
            assert not list((tmp_path / "transfers").glob("*/"))
    finally:
        registry.close()


def test_runnable_dag_artifact_executes_full_text_rag(tmp_path):
    corpus = _prepare_corpus(tmp_path)
    compiled = compile_graph_definition(_dag_definition(tmp_path / "artifact-index.sqlite3", "json"))
    artifact_dir = tmp_path / "runnable-artifact"
    build_graph_artifact(compiled, artifact_dir)
    registry = IndexRegistry()
    try:
        with PipelineRunner(artifact_dir) as runner:
            result = runner.run({"corpus_path": str(corpus), "question": QUESTION},
                                rag=E2ERagContext(), index_registry=registry, user_id="e2e-user")
        _assert_e2e_result(result)
    finally:
        registry.close()


def test_dag_and_classic_produce_equivalent_answer_for_same_text_rag_case(tmp_path):
    corpus = _prepare_corpus(tmp_path)
    dag_registry = IndexRegistry()
    classic_registry = IndexRegistry()
    try:
        dag = GraphRuntime(
            compile_graph_definition(_dag_definition(tmp_path / "dag-index.sqlite3", "json")),
            rag=E2ERagContext(), index_registry=dag_registry, user_id="e2e-user",
            transfer_root=str(tmp_path / "dag-transfers"),
        ).run({"corpus_path": str(corpus), "question": QUESTION})

        classic_stages = [stage for stage in _stages(tmp_path / "classic-index.sqlite3") if stage["id"] != "corpus"]
        classic = ClassicMethodPipeline(
            classic_stages,
            bindings={"ingest.path": "corpus_path"},
            outputs={"evidence": "retrieve.evidence", "context": "context.context", "answer": "generate.answer"},
            transport={"mode": "json", "inline_threshold_bytes": 128, "max_payload_bytes": 2_000_000},
        ).run({"corpus_path": str(corpus), "question": QUESTION}, rag=E2ERagContext(),
              index_registry=classic_registry, user_id="e2e-user",
              transfer_root=str(tmp_path / "classic-transfers"))

        _assert_e2e_result(dag)
        _assert_e2e_result(classic)
        assert dag.outputs["answer"] == classic.outputs["answer"]
        assert [item.text for item in dag.outputs["evidence"]] == [item.text for item in classic.outputs["evidence"]]
    finally:
        dag_registry.close()
        classic_registry.close()
