import json
from pathlib import Path

import pytest

from rcag.core import ConfigurationError
from rcag.oracle import InputProfile, StageOracle
from rcag.oracle_benchmark import BenchmarkCase, StageBenchmarkHarness
from rcag.stage_catalog import standard_catalog


def _case():
    return BenchmarkCase(
        case_id="normalize-1",
        input_ports={"text": "  RCAG   Oracle  "},
        expected_output={"value": "RCAG Oracle"},
        dataset_fingerprint="sha256:fixture-dataset-v1",
    )


def _quality(candidate, case, output):
    return 1.0 if output == case.expected_output else 0.0


def _cost(candidate, case, output, elapsed_ms):
    # This is a test estimator with explicit provenance, not a framework default.
    return 0.001


def _complexity(candidate, case, output):
    return 0.1


def _evolution(candidate, case, output):
    return 0.8


def test_builtin_capability_metadata_is_present_and_exposed_by_oracle():
    catalog = standard_catalog()
    methods = catalog.methods()
    assert len(methods) >= 30
    assert all(spec.capabilities for spec in methods)
    assert all(spec.complexity_class and spec.cost_model and spec.data_kinds and spec.quality_metrics for spec in methods)
    candidates = StageOracle(rules=(), catalog=catalog).candidates("embedding")
    tfidf = next(item for item in candidates if item.method == "tfidf")
    assert "sparse_embedding" in tfidf.capabilities
    assert tfidf.complexity_class == "O(n·v)"
    assert tfidf.cost_model == "local_compute"
    generation = next(item for item in catalog.methods("generation") if item.method == "rag")
    assert generation.cost_model == "provider_dependent"
    assert "context_conditioned_generation" in generation.capabilities
    assert "grounded_generation" not in generation.capabilities


def test_required_capability_uses_declared_metadata_not_method_name_guessing():
    report = StageOracle(rules=()).evaluate(
        "embedding", InputProfile(contract="ChunkBatch", required_capabilities=frozenset({"sparse_embedding"})))
    eligible = {item.candidate.candidate_id for item in report.eligible}
    assert "embedding/tfidf" in eligible
    assert "embedding/sentence-transformers" not in eligible


def test_benchmark_harness_executes_real_processor_and_ranks_only_complete_metrics():
    oracle = StageOracle(rules=())
    harness = StageBenchmarkHarness(oracle, repeats=3, warmups=1,
        quality_evaluator=_quality, cost_evaluator=_cost,
        complexity_evaluator=_complexity, evolution_evaluator=_evolution)
    report = harness.run("transform", InputProfile(contract="Text"), [_case()],
                         candidate_ids=["transform/normalize"])
    result = report.candidates[0]
    assert result.status == "measured"
    assert result.sample_count == 3
    assert result.output_contract_passed
    assert result.quality == 1.0
    assert result.latency_median_ms is not None and result.latency_median_ms >= 0
    assert result.latency_p95_ms is not None and result.latency_p95_ms >= result.latency_median_ms
    assert report.oracle_report.ranked[0].candidate.candidate_id == "transform/normalize"
    assert report.oracle_report.ranked[0].benchmark.metric_sources["quality"] == "_quality"
    json.loads(json.dumps(report.to_dict()))


def test_benchmark_without_metric_evaluators_measures_but_does_not_fake_rank():
    harness = StageBenchmarkHarness(StageOracle(rules=()), repeats=2, warmups=0)
    report = harness.run("transform", InputProfile(contract="Text"), [_case()],
                         candidate_ids=["transform/normalize"])
    result = report.candidates[0]
    assert result.status == "measured_partial"
    assert result.latency_median_ms is not None
    assert set(result.missing_metrics) == {"quality", "cost_per_1k", "complexity_score", "evolution_score"}
    assert report.oracle_report.ranked == ()
    assert report.oracle_report.unbenchmarked


def test_benchmark_blocks_remote_and_side_effecting_methods_by_default():
    harness = StageBenchmarkHarness(StageOracle(rules=()), repeats=1, warmups=0)
    remote = harness.run("generation", InputProfile(contract="GenerationInput", input_ports={"input": "GenerationInput"}),
        [BenchmarkCase("g", {"input": object()}, "sha256:ds")], candidate_ids=["generation/openai-compatible"])
    assert remote.candidates[0].status == "blocked_remote_policy"
    indexing = harness.run("indexing", InputProfile(contract="Text"),
        [BenchmarkCase("i", {"path": "not-used"}, "sha256:ds")], candidate_ids=["indexing/rag-handle"])
    assert indexing.candidates[0].status == "blocked_side_effect_policy"


def test_benchmark_rejects_duplicate_case_ids_and_mixed_dataset_fingerprints():
    harness = StageBenchmarkHarness(StageOracle(rules=()), repeats=1, warmups=0)
    case = _case()
    with pytest.raises(ConfigurationError, match="unique"):
        harness.run("transform", InputProfile(contract="Text"), [case, case])
    with pytest.raises(ConfigurationError, match="same dataset fingerprint"):
        harness.run("transform", InputProfile(contract="Text"), [case, BenchmarkCase("other", case.input_ports, "sha256:other")])


def test_benchmark_records_contract_failure_instead_of_scoring_bad_output():
    # A malformed input is reported as a failed candidate run; it is not ranked.
    harness = StageBenchmarkHarness(StageOracle(rules=()), repeats=1, warmups=0,
        quality_evaluator=_quality, cost_evaluator=_cost,
        complexity_evaluator=_complexity, evolution_evaluator=_evolution)
    bad = BenchmarkCase("bad", {"text": 123}, "sha256:fixture-dataset-v1")
    report = harness.run("transform", InputProfile(contract="Text"), [bad],
                         candidate_ids=["transform/normalize"])
    assert report.candidates[0].status == "failed"
    assert report.candidates[0].error_type == "ComponentError"
    assert report.oracle_report.ranked == ()


def test_oracle_catalog_cli_lists_declared_metadata(capsys):
    from rcag.cli import main
    assert main(["oracle-catalog", "--stage-type", "chunking"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["count"] == 5
    assert {item["method"] for item in payload["methods"]} == {"recursive", "hierarchical", "sentence-aware", "markdown-sections", "semantic-boundary"}
    assert all(item["capabilities"] and item["complexity_class"] and item["cost_model"] for item in payload["methods"])


def test_explicitly_requested_candidate_excluded_by_contract_is_reported_not_silently_dropped():
    harness = StageBenchmarkHarness(StageOracle(rules=()), repeats=1, warmups=0)
    report = harness.run("embedding", InputProfile(contract="DocumentBatch"),
        [BenchmarkCase("bad-contract", {"chunks": []}, "sha256:ds")],
        candidate_ids=["embedding/tfidf"])
    assert len(report.candidates) == 1
    assert report.candidates[0].status == "excluded_by_oracle"
    assert "Input contract" in report.candidates[0].error


def test_p95_latency_is_used_for_hard_budget_even_if_median_is_lower():
    from rcag.oracle import BenchmarkObservation
    oracle = StageOracle(rules=())
    observation = BenchmarkObservation(
        candidate_id="transform/normalize", quality=1, latency_ms=10, cost_per_1k=0,
        complexity_score=.1, evolution_score=.5, sample_count=10,
        dataset_fingerprint="sha256:ds", config_fingerprint="sha256:cfg",
        latency_p95_ms=60, metric_sources={"latency": "perf_counter"})
    report = oracle.evaluate("transform", InputProfile(contract="Text", latency_budget_ms=50),
                             benchmark_observations=[observation])
    target = next(x for x in report.decisions if x.candidate.candidate_id == "transform/normalize")
    assert not target.eligible
    assert any("p95 latency 60" in reason for reason in target.excluded_reasons)


def test_custom_stage_metadata_is_validated_and_defaults_to_non_builtin():
    from rcag.stages.catalog import StageMethod
    from rcag.contracts.dynamic import PortContract
    spec = StageMethod("customer", "clean", {"text": PortContract("Text")},
                       {"value": PortContract("Text")}, processor=lambda p, c, x: {"value": p["text"]})
    assert spec.built_in is False
    assert spec.complexity_class == "unknown"
    with pytest.raises(ConfigurationError, match="complexity_class"):
        StageMethod("customer", "bad", {}, {"value": PortContract("Text")},
                    complexity_class="", processor=lambda p, c, x: {"value": "x"})


def test_oracle_benchmark_cli_executes_a_local_stage_from_json(tmp_path, capsys):
    from rcag.cli import main
    profile_path = tmp_path / "profile.json"
    cases_path = tmp_path / "cases.json"
    report_path = tmp_path / "report.json"
    profile_path.write_text(json.dumps({"contract": "Text", "input_ports": {"text": "Text"}}), encoding="utf-8")
    cases_path.write_text(json.dumps({
        "dataset_fingerprint": "sha256:cli-fixture-v1",
        "cases": [{"case_id": "one", "input_ports": {"text": "  hello   world "}}],
    }), encoding="utf-8")
    assert main(["oracle-benchmark", "transform", "--profile-json", str(profile_path),
                 "--cases-json", str(cases_path), "--candidate", "transform/normalize",
                 "--repeats", "2", "--warmups", "0", "--output", str(report_path)]) == 0
    result = json.loads(report_path.read_text(encoding="utf-8"))
    assert result["summary"]["executed"] == 1
    assert result["candidate_results"][0]["status"] == "measured_partial"
    assert result["candidate_results"][0]["output_contract_passed"] is True
    json.loads(capsys.readouterr().out)


def test_budget_exclusion_preserves_measured_benchmark_for_explanation():
    from rcag.oracle import BenchmarkObservation
    observation = BenchmarkObservation("transform/normalize", .9, 10, .1, .2, .5, 4,
                                       "sha256:ds", "sha256:cfg", latency_p95_ms=70)
    report = StageOracle(rules=()).evaluate("transform", InputProfile(contract="Text", latency_budget_ms=50),
                                            benchmark_observations=[observation])
    decision = next(d for d in report.decisions if d.candidate.candidate_id == "transform/normalize")
    assert decision.eligible is False
    assert decision.benchmarked is True
    assert decision.benchmark is observation


def test_single_candidate_ranking_uses_neutral_not_perfect_score_for_tied_metrics():
    from rcag.oracle import BenchmarkObservation
    observation = BenchmarkObservation("transform/normalize", .5, 10, .1, .2, .5, 3,
                                       "sha256:ds", "sha256:cfg")
    report = StageOracle(rules=()).evaluate("transform", InputProfile(contract="Text"),
                                            benchmark_observations=[observation])
    decision = next(d for d in report.ranked if d.candidate.candidate_id == "transform/normalize")
    assert decision.score == pytest.approx(.5)


def test_cli_json_output_serializes_vector_batches_structurally_and_redacts_handles(capsys):
    from rcag.cli import _print
    from rcag.contracts.stage_io import VectorBatch
    from rcag.index_handles import IndexHandle
    _print({"vectors": VectorBatch(("chunk-1",), ((0.25, 0.75),)),
            "handle": IndexHandle("private-id", "sqlite", "generation-1"),
            "api_key": "secret-value"})
    payload = json.loads(capsys.readouterr().out)
    assert payload["vectors"]["ids"] == ["chunk-1"]
    assert payload["vectors"]["vectors"] == [[0.25, 0.75]]
    assert payload["handle"]["identifier"] == "[redacted]"
    assert payload["api_key"] == "[redacted]"


def test_compiled_dag_artifact_emits_structured_vector_batch_json(tmp_path):
    import os
    import subprocess
    import sys
    from rcag.compiler.dag_v2 import compile_graph_definition
    from rcag.compiler.dag_artifact import build_graph_artifact

    spec = {
        "schema_version": "2",
        "pipeline": {"id": "oracle_artifact_smoke", "config": {"max_workers": 1, "fail_fast": True,
            "transport": {"mode": "auto", "inline_threshold_bytes": 1024, "max_payload_bytes": 1024 * 1024}}},
        "stages": [
            {"id": "source", "type": "input", "method": "external", "config": {"key": "source_path"}},
            {"id": "ingest", "type": "ingestion", "method": "local-files", "config": {"max_file_bytes": 100000}},
            {"id": "parse", "type": "parsing", "method": "default", "config": {}},
            {"id": "clean", "type": "cleaning", "method": "text-cleaner", "config": {}},
            {"id": "metadata", "type": "metadata_enrichment", "method": "source-metadata", "config": {}},
            {"id": "chunk", "type": "chunking", "method": "recursive", "config": {"chunk_size": 100, "overlap": 0}},
            {"id": "embed", "type": "embedding", "method": "tfidf", "config": {"max_features": 64}},
        ],
        "connections": [
            {"from": "source.value", "to": "ingest.path"},
            {"from": "ingest.documents", "to": "parse.documents"},
            {"from": "parse.documents", "to": "clean.documents"},
            {"from": "clean.documents", "to": "metadata.documents"},
            {"from": "metadata.documents", "to": "chunk.documents"},
            {"from": "chunk.chunks", "to": "embed.chunks"},
        ],
        "outputs": [{"from": "embed.vectors", "name": "vectors"}],
    }
    artifact = tmp_path / "artifact"
    build_graph_artifact(compile_graph_definition(spec), artifact)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "sample.txt").write_text("RCAG structured artifact output test.\n", encoding="utf-8")
    root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run([sys.executable, str(artifact / "pipeline.py"),
        json.dumps({"source_path": str(corpus)})], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr + completed.stdout
    payload = json.loads(completed.stdout)
    assert payload["status"] == "succeeded"
    vectors = payload["outputs"]["vectors"]
    assert isinstance(vectors, dict)
    assert len(vectors["ids"]) == len(vectors["vectors"]) == 1
    assert len(vectors["vectors"][0]) > 0


def test_sdist_manifest_explicitly_includes_current_release_docs():
    from pathlib import Path
    manifest = Path(__file__).resolve().parents[1] / "MANIFEST.in"
    text = manifest.read_text(encoding="utf-8")
    for filename in ("RELEASE_NOTES_2.8.5.md", "RUN_PROJECT_285.md", "CAPABILITY_MATRIX_285.md",
                     "RCAG_2.8.5_REPORT_FA.md", "TEST_REPORT_285.md", "RELEASE_MANIFEST_285.json"):
        assert f"include {filename}" in text
