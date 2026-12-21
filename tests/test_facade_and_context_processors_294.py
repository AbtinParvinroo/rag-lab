"""Behavioral tests for the RCAG compiler facade and context-window processors."""
import json
from pathlib import Path

import pytest

from rcag.core import ConfigurationError, RetrievedChunk
from rcag.facade import CompiledPipeline, RCAG
from rcag.stages.context_window.processors import (
    _budget,
    _relevance_compression,
    _token_budget,
)

GRAPH_V2 = """schema_version: '2'
pipeline:
  id: facade_graph
stages:
  - id: literal
    type: literal
    method: value
    config:
      value: facade-value
outputs:
  - from: literal.value
    name: result
"""

LEGACY_V1 = """schema_version: 1
pipeline:
  name: facade_legacy
  config:
    database_path: ./data/index.sqlite3
    embedder_path: ./data/embedder.json
  stages:
    - id: ingest
      type: ingestion
      method: local-files
"""


def test_facade_compiles_validates_and_inspects_graph_definition(tmp_path):
    source = tmp_path / "graph.yaml"
    source.write_text(GRAPH_V2, encoding="utf-8")
    rag = RCAG()

    artifact = rag.compile(source, output_dir=tmp_path / "artifact")
    assert Path(artifact["artifact_dir"]).is_dir()
    assert artifact["artifact_zip"].endswith(".zip")

    validation = rag.validate(source)
    assert validation["valid"] is True and validation["schema_version"] == 2
    assert validation["stages"] == ["literal"]

    compiled = rag.Pipeline(source, output_dir=tmp_path / "facade")
    assert isinstance(compiled, CompiledPipeline)
    manifest = compiled.inspect()
    assert manifest["pipeline_name"] == "facade_graph"
    result = compiled.run()
    assert result.status == "succeeded"
    assert result.outputs == {"result": "facade-value"}

    with pytest.raises(ValueError, match="execute=True requires source_path"):
        rag.Pipeline(source, output_dir=tmp_path / "missing", execute=True)

    with pytest.raises(ValueError, match="operation must be"):
        rag.run(artifact["artifact_dir"], operation="index", path=None)
    with pytest.raises(ValueError, match="operation must be"):
        rag.run(artifact["artifact_dir"], operation="query", query=None)


def test_facade_compiles_validates_executes_and_indexes_legacy_definition(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "legacy.yaml"
    source.write_text(LEGACY_V1, encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("Ada built the Analytical Engine.", encoding="utf-8")
    rag = RCAG()

    validation = rag.validate(source)
    assert validation["valid"] is True and validation["name"] == "facade_legacy"
    assert validation["stages"] and all(isinstance(item, str) for item in validation["stages"])
    assert validation["config"]["database_path"] == "./data/index.sqlite3"

    compiled = rag.Pipeline(source, output_dir=tmp_path / "artifact")
    assert isinstance(compiled, CompiledPipeline)
    indexed = compiled.index(docs)
    assert indexed["result"]["documents"] == 1 and indexed["result"]["chunks"] == 1
    assert Path(indexed["result"]["database_path"]).exists()
    assert rag.run(tmp_path / "artifact", operation="index", path=docs)["result"]["documents"] == 1
    with pytest.raises(ValueError, match="execute=True requires"):
        rag.Pipeline(source, output_dir=tmp_path / "artifact2", execute=True)


def test_facade_execute_index_returns_artifact_and_execution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "legacy.yaml"
    source.write_text(LEGACY_V1, encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("Evidence text for indexing.", encoding="utf-8")
    result = RCAG().Pipeline(source, output_dir=tmp_path / "artifact", execute=True, source_path=docs)
    assert set(result) == {"artifact", "execution"}
    assert result["execution"]["result"]["documents"] == 1
    with pytest.raises(ValueError, match="execute=True requires"):
        RCAG().Pipeline(source, output_dir=tmp_path / "artifact2", execute=True)


def _evidence():
    return [
        RetrievedChunk("c1", "d1", "alpha beta gamma", 0.9, "a.txt", {}),
        RetrievedChunk("c2", "d2", "delta epsilon", 0.5, "b.txt", {}),
    ]


def test_context_budget_processor_assembles_bounded_evidence():
    output = _budget({"context": {"text": "", "evidence": _evidence()}}, {"max_chars": 70}, None)
    context = output["context"]
    assert "c1" in context["text"] and len(context["text"]) <= 70
    assert [item.chunk_id for item in context["evidence"]] == ["c1"]


def test_token_budget_processor_validates_required_configuration():
    for config in ({}, {"max_tokens": 0, "tokenizer_encoding": "cl100k_base"},
                   {"max_tokens": True, "tokenizer_encoding": "cl100k_base"},
                   {"max_tokens": 10, "tokenizer_encoding": ""},
                   {"max_tokens": 10}, {"max_tokens": 10, "tokenizer_encoding": 123}):
        with pytest.raises(ConfigurationError, match="token-budget"):
            _token_budget({"context": {"evidence": _evidence()}}, config, None)


def test_relevance_compression_filters_chunks_by_query_term_overlap():
    output = _relevance_compression(
        {"query": "alpha gamma", "context": {"evidence": _evidence()}},
        {"min_overlap": 0.5, "max_chars": 200},
        None,
    )
    context = output["context"]
    assert [item.chunk_id for item in context["evidence"]] == ["c1"]
    assert "alpha beta gamma" in context["text"]

    empty_query = _relevance_compression(
        {"query": "!!", "context": {"evidence": _evidence()}}, {"min_overlap": 0.0}, None
    )
    assert len(empty_query["context"]["evidence"]) == 2

    for invalid in (-0.1, 1.1, True, "0.5"):
        with pytest.raises(ConfigurationError, match="min_overlap"):
            _relevance_compression(
                {"query": "alpha", "context": {"evidence": _evidence()}}, {"min_overlap": invalid}, None
            )
