"""Behavioral CLI tests for validation, compilation, artifacts, exports and oracles."""
import json
import zipfile
from pathlib import Path

import pytest

from rcag.cli import _decode_oracle_benchmark_value, main
from rcag.contracts.stage_io import (
    ChunkBatch, DocumentBatch, GenerationInput, GenerationOutput, QueryInput,
    RetrievalBatch, VectorBatch,
)
from rcag.core import RetrievedChunk
from rcag.pipeline import RAGConfig

GRAPH_V2 = """schema_version: '2'
pipeline:
  id: cli_graph
stages:
  - id: literal
    type: literal
    method: value
    config:
      value: hello
outputs:
  - from: literal.value
    name: result
"""

LEGACY_V1 = """schema_version: 1
pipeline:
  name: cli_legacy
  config:
    database_path: ./data/index.sqlite3
    embedder_path: ./data/embedder.json
  stages:
    - id: ingest
      type: ingestion
      method: local-files
"""


def _run(capsys, argv):
    status = main(argv)
    captured = capsys.readouterr()
    return status, json.loads(captured.out)


def test_decode_oracle_benchmark_values_accepts_known_contracts():
    assert _decode_oracle_benchmark_value("Text", "hello") == "hello"
    assert _decode_oracle_benchmark_value("JsonObject", {"a": 1}) == {"a": 1}
    documents = _decode_oracle_benchmark_value(
        "DocumentBatch", {"documents": [{"doc_id": "d1", "text": "alpha", "source": "a.txt"}]}
    )
    assert isinstance(documents, DocumentBatch) and documents.documents[0].text == "alpha"
    chunks = _decode_oracle_benchmark_value(
        "ChunkBatch",
        {"chunks": [{"chunk_id": "c1", "doc_id": "d1", "text": "alpha", "start_offset": 0, "end_offset": 5}]},
    )
    assert isinstance(chunks, ChunkBatch) and chunks.chunks[0].chunk_id == "c1"
    evidence_item = {"chunk_id": "c1", "doc_id": "d1", "text": "alpha", "score": 0.9, "source": "a.txt"}
    evidence = _decode_oracle_benchmark_value("Evidence", [evidence_item])
    assert isinstance(evidence, tuple) and isinstance(evidence[0], RetrievedChunk)
    context = _decode_oracle_benchmark_value("Context", {"text": "alpha", "evidence": [evidence_item]})
    assert context["text"] == "alpha" and context["evidence"][0].chunk_id == "c1"
    query = _decode_oracle_benchmark_value("QueryInput", {"query": "what?", "top_k": 2})
    assert isinstance(query, QueryInput) and query.top_k == 2
    retrieval = _decode_oracle_benchmark_value("RetrievalBatch", {"query": "what?", "chunks": [evidence_item]})
    assert isinstance(retrieval, RetrievalBatch) and retrieval.chunks[0].chunk_id == "c1"
    generation_input = _decode_oracle_benchmark_value(
        "GenerationInput", {"query": "what?", "context": "alpha", "sources": []}
    )
    assert isinstance(generation_input, GenerationInput) and generation_input.query == "what?"
    generation_output = _decode_oracle_benchmark_value("GenerationOutput", {"text": "answer", "usage": {}})
    assert isinstance(generation_output, GenerationOutput) and generation_output.text == "answer"
    vector_batch = _decode_oracle_benchmark_value(
        "VectorBatch", {"ids": ["c1"], "vectors": [[1.0, 0.0]], "metadata": [{"source": "a.txt"}]}
    )
    assert isinstance(vector_batch, VectorBatch) and vector_batch.ids == ("c1",)


@pytest.mark.parametrize("kind,value", [
    ("DocumentBatch", []),
    ("DocumentBatch", {"documents": "not-a-list"}),
    ("ChunkBatch", {"chunks": "not-a-list"}),
    ("Evidence", {"not": "a-list"}),
    ("Context", {"text": 1, "evidence": []}),
    ("Context", {"text": "x", "evidence": "bad"}),
    ("QueryInput", []),
    ("RetrievalBatch", {"query": "q"}),
    ("GenerationInput", []),
    ("GenerationInput", {"query": "q", "context": "c", "sources": ["not-an-object"]}),
    ("GenerationOutput", []),
    ("VectorBatch", []),
    ("IndexHandle", "opaque"),
    ("AgentResult", {"status": "succeeded"}),
    ("UnsupportedKind", "value"),
])
def test_decode_oracle_benchmark_values_rejects_untrusted_or_malformed_inputs(kind, value):
    with pytest.raises(ValueError):
        _decode_oracle_benchmark_value(kind, value)


def test_validate_config_and_index_commands_use_real_files(tmp_path, capsys, monkeypatch):
    config_path = RAGConfig(database_path=str(tmp_path / "index.sqlite3")).to_json(tmp_path / "config.json")
    status, payload = _run(capsys, ["validate-config", str(config_path)])
    assert status == 0 and payload["valid"] is True
    assert payload["config"]["database_path"] == str(tmp_path / "index.sqlite3")

    bad = tmp_path / "bad.json"
    bad.write_text('{"unknown_field": true}', encoding="utf-8")
    status, payload = _run(capsys, ["validate-config", str(bad)])
    assert status == 2 and payload["status"] == "failed" and payload["error_type"] == "ConfigurationError"

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("Ada built the Analytical Engine.", encoding="utf-8")
    status, payload = _run(capsys, ["index", str(docs), "--config", str(config_path)])
    assert status == 0 and payload["documents"] == 1 and payload["chunks"] == 1
    assert Path(payload["manifest_path"]).is_file()
    assert Path(payload["database_path"]).is_file()

    components_status, components = _run(capsys, ["components"])
    assert components_status == 0 and components
    assert all("component_id" in item and "optional_dependency" in item for item in components)


def test_serve_requires_environment_credentials_and_dispatches_to_managed_api(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RCAG_SERVE_TOKEN", raising=False)
    monkeypatch.delenv("RCAG_SERVE_TENANT", raising=False)
    monkeypatch.delenv("RCAG_ENV", raising=False)
    status, payload = _run(capsys, ["serve", "--root", str(tmp_path / "root")])
    assert status == 2 and payload["error_type"] == "ValueError"
    assert "RCAG_SERVE_TOKEN" in payload["error"]

    captured = {}
    import rcag.managed_api as managed_api

    def fake_serve(settings, *, host, port, allow_remote_bind):
        captured.update(settings=settings, host=host, port=port, allow_remote_bind=allow_remote_bind)

    monkeypatch.setattr(managed_api, "serve", fake_serve)
    monkeypatch.setenv("RCAG_SERVE_TOKEN", "t" * 32)
    monkeypatch.setenv("RCAG_SERVE_TENANT", "a" * 32)
    monkeypatch.setenv("RCAG_LLM_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("RCAG_LLM_MODEL", "fixture-model")
    status = main(["serve", "--root", str(tmp_path / "root"), "--port", "9001",
                   "--host", "127.0.0.1"])
    assert status == 0 and capsys.readouterr().out == ""
    assert captured["host"] == "127.0.0.1" and captured["port"] == 9001
    assert captured["allow_remote_bind"] is False
    assert captured["settings"].root == tmp_path / "root"
    assert captured["settings"].llm_model == "fixture-model"
    assert captured["settings"].environment == "development"


def test_serve_production_mode_requires_strong_token_and_explicit_llm(tmp_path, capsys, monkeypatch):
    captured = {}
    import rcag.managed_api as managed_api

    def fake_serve(settings, *, host, port, allow_remote_bind):
        captured.update(settings=settings, host=host, port=port, allow_remote_bind=allow_remote_bind)

    monkeypatch.setattr(managed_api, "serve", fake_serve)
    monkeypatch.setenv("RCAG_ENV", "production")
    monkeypatch.setenv("RCAG_SERVE_TOKEN", "t" * 32)
    monkeypatch.setenv("RCAG_SERVE_TENANT", "a" * 32)
    monkeypatch.delenv("RCAG_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("RCAG_LLM_MODEL", raising=False)
    status, payload = _run(capsys, ["serve", "--root", str(tmp_path / "root")])
    assert status == 2 and payload["error_type"] == "ValueError"
    assert "RCAG_LLM_BASE_URL" in payload["error"]

    monkeypatch.setenv("RCAG_LLM_BASE_URL", "https://llm.example.invalid/v1")
    monkeypatch.setenv("RCAG_LLM_MODEL", "prod-model")
    monkeypatch.setenv("RCAG_SERVE_TOKEN", "t" * 24)
    status, payload = _run(capsys, ["serve", "--root", str(tmp_path / "root")])
    assert status == 2 and payload["error_type"] == "ConfigurationError"
    assert "32+ character" in payload["error"]

    monkeypatch.setenv("RCAG_SERVE_TOKEN", "t" * 32)
    status = main(["serve", "--root", str(tmp_path / "root"), "--port", "9001", "--host", "127.0.0.1"])
    assert status == 0
    assert captured["settings"].environment == "production"
    assert captured["settings"].llm_base_url == "https://llm.example.invalid/v1"
    assert captured["settings"].llm_model == "prod-model"

    monkeypatch.setenv("RCAG_ENV", "staging")
    status, payload = _run(capsys, ["serve", "--root", str(tmp_path / "root")])
    assert status == 2 and payload["error_type"] == "ValueError"
    assert "RCAG_ENV" in payload["error"]


def test_export_source_command_writes_zip_and_rejects_partial_custom_configuration(tmp_path, capsys):
    destination = tmp_path / "export.zip"
    status, payload = _run(capsys, ["export-source", "--methods", "recursive", "tfidf",
                                    "--output", str(destination)])
    assert status == 0 and payload["python_files"] >= 1
    with zipfile.ZipFile(destination) as archive:
        assert "rcag/chunking.py" in archive.namelist()
        manifest = json.loads(archive.read("export_manifest.json"))
        assert set(manifest["selected_methods"]) == {"recursive", "tfidf"}

    status, payload = _run(capsys, ["export-source", "--methods", "recursive",
                                    "--custom-root", str(tmp_path), "--output", str(tmp_path / "bad.zip")])
    assert status == 2 and "both --custom-root and --custom-manifest" in payload["error"]
    status, payload = _run(capsys, ["export-source", "--stage-registrar", "broken",
                                    "--output", str(tmp_path / "bad.zip")])
    assert status == 2 and "--stage-registrar" in payload["error"]

    module = tmp_path / "owned.py"
    module.write_text("def owned_factory(**kwargs):\n    return kwargs\n", encoding="utf-8")
    manifest = tmp_path / "custom.json"
    manifest.write_text(json.dumps({"owned": {"file": "owned.py", "factory": "owned_factory",
                                              "input_contract": "Text", "output_contract": "Text"}}),
                        encoding="utf-8")
    custom_zip = tmp_path / "custom.zip"
    status, payload = _run(capsys, ["export-source", "--methods", "recursive", "--output", str(custom_zip),
                                    "--custom-root", str(tmp_path), "--custom-manifest", str(manifest)])
    assert status == 0 and zipfile.ZipFile(custom_zip).testzip() is None
    with zipfile.ZipFile(custom_zip) as archive:
        manifest_payload = json.loads(archive.read("export_manifest.json"))
        assert "owned" in manifest_payload["selected_methods"]
        assert "customer_modules/owned.py" in archive.namelist()


def test_oracle_command_reports_measured_plan_and_rejects_bad_profiles(tmp_path, capsys):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"contract": "Text", "input_ports": {"text": "Text"},
                                   "required_capabilities": ["normalization"],
                                   "available_dependencies": ["tiktoken"]}), encoding="utf-8")
    report_path = tmp_path / "oracle-report.json"
    benchmarks = tmp_path / "benchmarks.json"
    benchmarks.write_text("[]", encoding="utf-8")
    status, payload = _run(capsys, ["oracle", "transform", "--profile-json", str(profile),
                                    "--benchmarks", str(benchmarks), "--output", str(report_path)])
    assert status == 0 and payload["stage_type"] == "transform"
    assert json.loads(report_path.read_text(encoding="utf-8")) == payload

    bad_profile = tmp_path / "bad-profile.json"
    bad_profile.write_text("[]", encoding="utf-8")
    status, payload = _run(capsys, ["oracle", "transform", "--profile-json", str(bad_profile)])
    assert status == 2 and "profile JSON must be an object" in payload["error"]

    profile.write_text('{"contract": "Text"}', encoding="utf-8")
    benchmarks.write_text("{}", encoding="utf-8")
    status, payload = _run(capsys, ["oracle", "transform", "--profile-json", str(profile),
                                    "--benchmarks", str(benchmarks)])
    assert status == 2 and "benchmark JSON must be an array" in payload["error"]


def test_oracle_benchmark_cli_rejects_malformed_profiles_cases_and_candidates(tmp_path, capsys):
    good_profile = tmp_path / "profile.json"
    good_profile.write_text(json.dumps({"contract": "Text", "input_ports": {"text": "Text"}}), encoding="utf-8")
    cases = tmp_path / "cases.json"

    bad_profile = tmp_path / "bad-profile.json"
    bad_profile.write_text("[]", encoding="utf-8")
    status, payload = _run(capsys, ["oracle-benchmark", "transform", "--profile-json", str(bad_profile),
                                    "--cases-json", str(cases)])
    assert status == 2 and "profile JSON must be an object" in payload["error"]

    cases.write_text("[]", encoding="utf-8")
    status, payload = _run(capsys, ["oracle-benchmark", "transform", "--profile-json", str(good_profile),
                                    "--cases-json", str(cases)])
    assert status == 2 and "cases array" in payload["error"]

    cases.write_text('{"cases": []}', encoding="utf-8")
    status, payload = _run(capsys, ["oracle-benchmark", "transform", "--profile-json", str(good_profile),
                                    "--cases-json", str(cases)])
    assert status == 2 and "dataset_fingerprint" in payload["error"]

    cases.write_text(json.dumps({"dataset_fingerprint": "sha256:cli-v1", "cases": [
        {"case_id": "bad", "input_ports": {"text": "hello", "unknown": "x"}}]}), encoding="utf-8")
    status, payload = _run(capsys, ["oracle-benchmark", "transform", "--profile-json", str(good_profile),
                                    "--cases-json", str(cases)])
    assert status == 2 and "unknown input port" in payload["error"]

    cases.write_text(json.dumps({"dataset_fingerprint": "sha256:cli-v1", "cases": [
        {"case_id": "bad", "input_ports": []}]}), encoding="utf-8")
    status, payload = _run(capsys, ["oracle-benchmark", "transform", "--profile-json", str(good_profile),
                                    "--cases-json", str(cases)])
    assert status == 2 and "must contain input_ports" in payload["error"]

    cases.write_text(json.dumps({"dataset_fingerprint": "sha256:cli-v1", "cases": []}), encoding="utf-8")
    status, payload = _run(capsys, ["oracle-benchmark", "transform", "--profile-json", str(good_profile),
                                    "--cases-json", str(cases), "--candidate", "transform/missing"])
    assert status == 2 and "No catalog candidates" in payload["error"]

    configs = tmp_path / "configs.json"
    configs.write_text("[]", encoding="utf-8")
    cases.write_text(json.dumps({"dataset_fingerprint": "sha256:cli-v1", "cases": [
        {"case_id": "one", "input_ports": {"text": "hello"}}]}), encoding="utf-8")
    status, payload = _run(capsys, ["oracle-benchmark", "transform", "--profile-json", str(good_profile),
                                    "--cases-json", str(cases), "--configs-json", str(configs)])
    assert status == 2 and "configs JSON must map" in payload["error"]


def test_oracle_pipeline_cli_validates_blueprint_and_observations(tmp_path, capsys):
    blueprint = tmp_path / "blueprint.json"
    observations = tmp_path / "observations.json"

    blueprint.write_text("[]", encoding="utf-8")
    status, payload = _run(capsys, ["oracle-pipeline", str(blueprint)])
    assert status == 2 and "pipeline_id" in payload["error"]

    blueprint.write_text(json.dumps({"pipeline_id": "x", "slots": {}, "edges": []}), encoding="utf-8")
    status, payload = _run(capsys, ["oracle-pipeline", str(blueprint)])
    assert status == 2 and "must be arrays" in payload["error"]

    blueprint.write_text(json.dumps({"pipeline_id": "x", "slots": [{"slot_id": "s"}], "edges": []}), encoding="utf-8")
    status, payload = _run(capsys, ["oracle-pipeline", str(blueprint)])
    assert status == 2 and "slots[0]" in payload["error"]

    blueprint.write_text(json.dumps({"pipeline_id": "x", "slots": [], "edges": [{"bad": 1}]}), encoding="utf-8")
    status, payload = _run(capsys, ["oracle-pipeline", str(blueprint)])
    assert status == 2 and "edges[0]" in payload["error"]

    valid_blueprint = {
        "pipeline_id": "cli_demo",
        "slots": [{
            "slot_id": "normalize", "stage_type": "transform",
            "profile": {"contract": "Text", "data_kind": "text", "requires_local": True,
                        "required_capabilities": ["normalization"],
                        "available_dependencies": ["tiktoken"]},
            "external_inputs": {"text": {"kind": "Text", "version": "1"}},
        }],
        "edges": [],
        "weights": {},
    }
    blueprint.write_text(json.dumps(valid_blueprint), encoding="utf-8")
    report_path = tmp_path / "pipeline-report.json"
    status, payload = _run(capsys, ["oracle-pipeline", str(blueprint), "--output", str(report_path),
                                    "--max-combinations", "5", "--max-search-nodes", "500"])
    assert status == 0 and payload["pipeline_id"] == "cli_demo"
    assert json.loads(report_path.read_text(encoding="utf-8")) == payload

    observations.write_text("{}", encoding="utf-8")
    status, payload = _run(capsys, ["oracle-pipeline", str(blueprint),
                                    "--observations-json", str(observations)])
    assert status == 2 and "observations must be a JSON array" in payload["error"]


def test_oracle_catalog_can_write_report_and_str_reports_errors(tmp_path, capsys):
    report_path = tmp_path / "catalog.json"
    status, payload = _run(capsys, ["oracle-catalog", "--output", str(report_path)])
    assert status == 0 and payload["count"] == 86
    assert json.loads(report_path.read_text(encoding="utf-8")) == payload
    assert any(item["candidate_id"] == "chunking/recursive" for item in payload["methods"])


def test_compile_inspect_and_graph_artifact_commands(tmp_path, capsys):
    source = tmp_path / "graph.yaml"
    source.write_text(GRAPH_V2, encoding="utf-8")
    artifact_dir = tmp_path / "artifact"
    status, compiled = _run(capsys, ["compile", str(source), "--output", str(artifact_dir)])
    assert status == 0 and Path(compiled["artifact_dir"]) == artifact_dir
    assert Path(compiled["artifact_zip"]).is_file()

    status, manifest = _run(capsys, ["inspect-artifact", str(artifact_dir)])
    assert status == 0 and manifest["pipeline_name"] == "cli_graph"

    status, result = _run(capsys, ["run-artifact", str(artifact_dir), "graph"])
    assert status == 0 and result["status"] == "succeeded"
    assert result["outputs"] == {"result": "hello"}

    status, payload = _run(capsys, ["run-artifact", str(artifact_dir), "index", "--path", str(tmp_path)])
    assert status == 2 and payload["error_type"] == "ConfigurationError"
    status, payload = _run(capsys, ["run-artifact", str(artifact_dir), "query", "--query", "hello"])
    assert status == 2 and payload["error_type"] == "ConfigurationError"

    with pytest.raises(SystemExit) as missing_path:
        main(["run-artifact", str(artifact_dir), "index"])
    assert missing_path.value.code == 2
    with pytest.raises(SystemExit) as missing_query:
        main(["run-artifact", str(artifact_dir), "query"])
    assert missing_query.value.code == 2


def test_validate_compile_and_run_legacy_artifact_commands(tmp_path, capsys, monkeypatch):
    source = tmp_path / "legacy.yaml"
    source.write_text(LEGACY_V1, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    status, validated = _run(capsys, ["validate-pipeline", str(source)])
    assert status == 0 and validated["valid"] is True and validated["schema_version"] == 1
    assert validated["stages"][0]["id"] == "ingest"
    assert {"ingestion", "chunking", "embedding", "retrieval", "generation"} <= {
        stage["type"] for stage in validated["stages"]}

    graph_source = tmp_path / "graph.yaml"
    graph_source.write_text(GRAPH_V2, encoding="utf-8")
    status, validated = _run(capsys, ["validate-pipeline", str(graph_source)])
    assert status == 0 and validated["schema_version"] == 2 and validated["pipeline"] == "cli_graph"

    artifact_dir = tmp_path / "legacy-artifact"
    status, compiled = _run(capsys, ["compile", str(source), "--output", str(artifact_dir)])
    assert status == 0 and Path(compiled["artifact_dir"]) == artifact_dir
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("Legacy ingest extracts this text.", encoding="utf-8")
    status, result = _run(capsys, ["run-artifact", str(artifact_dir), "index", "--path", str(docs)])
    assert status == 0 and result["status"] == "succeeded" and result["result"]["documents"] == 1
    status, result = _run(capsys, ["run-artifact", str(artifact_dir), "query", "--query", "Legacy ingest"])
    assert status == 2 and result["status"] == "failed"
