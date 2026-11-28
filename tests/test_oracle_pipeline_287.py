import json

import pytest

from rcag.contracts.dynamic import PortContract
from rcag.core import ConfigurationError
from rcag.oracle import InputProfile, OracleWeights
from rcag.oracle_pipeline import (
    CombinationExclusion, PipelineBenchmarkObservation, PipelineBlueprint,
    PipelineCombinationOracle, PipelineEdge, PipelineStageSlot,
)
from rcag.stages.catalog import StageCatalog, StageMethod


def _catalog():
    catalog = StageCatalog()
    catalog.register(StageMethod("source", "text", {}, {"out": PortContract("Text")},
        processor=lambda ports, config, context: {"out": "hello"}, capabilities=frozenset({"local"}),
        complexity_class="O(1)", cost_model="local", data_kinds=frozenset({"text"}), quality_metrics=frozenset({"exact_match"}), built_in=True))
    catalog.register(StageMethod("source", "evidence", {}, {"out": PortContract("Evidence")},
        processor=lambda ports, config, context: {"out": []}, capabilities=frozenset({"local"}),
        complexity_class="O(1)", cost_model="local", data_kinds=frozenset({"evidence"}), quality_metrics=frozenset({"exact_match"}), built_in=True))
    catalog.register(StageMethod("consume", "text", {"input": PortContract("Text")}, {"out": PortContract("Text")},
        processor=lambda ports, config, context: {"out": ports["input"]}, capabilities=frozenset({"local"}),
        complexity_class="O(n)", cost_model="local", data_kinds=frozenset({"text"}), quality_metrics=frozenset({"exact_match"}), built_in=True))
    catalog.register(StageMethod("consume", "evidence", {"input": PortContract("Evidence")}, {"out": PortContract("Text")},
        processor=lambda ports, config, context: {"out": str(ports["input"])}, capabilities=frozenset({"local"}),
        complexity_class="O(n)", cost_model="local", data_kinds=frozenset({"evidence"}), quality_metrics=frozenset({"exact_match"}), built_in=True))
    return catalog


def _blueprint():
    return PipelineBlueprint("demo", (
        PipelineStageSlot("produce", "source", InputProfile(contract="Any")),
        PipelineStageSlot("consume", "consume", InputProfile(contract="Any")),
    ), (PipelineEdge("produce", "out", "consume", "input"),))


def test_pipeline_oracle_uses_explicit_edges_and_prunes_incompatible_method_pairs():
    report = PipelineCombinationOracle(_catalog(), rules=()).plan(_blueprint())
    assert len(report.compatible_combinations) == 2  # text->text and evidence->evidence
    assert any("contract mismatch" in e.reason for e in report.exclusions)
    assert report.ranked == ()  # no measurements, no invented scores
    assert report.to_dict()["unbenchmarked_count"] == 2


def test_external_input_is_explicit_and_profile_cannot_silently_declare_wiring():
    with pytest.raises(ConfigurationError, match="cannot declare pipeline wiring"):
        PipelineStageSlot("x", "consume", InputProfile(contract="Text", input_ports={"input": "Text"}))


def test_pipeline_oracle_rejects_missing_input_wiring():
    bp = PipelineBlueprint("demo", (
        PipelineStageSlot("consume", "consume", InputProfile(contract="Any")),
    ), ())
    report = PipelineCombinationOracle(_catalog(), rules=()).plan(bp)
    assert report.compatible_combinations == ()
    assert any("Unconnected required input" in e.reason for e in report.exclusions)


def test_pipeline_oracle_rejects_cycles_and_unknown_ports():
    catalog = _catalog()
    cyclic = PipelineBlueprint("cycle", (
        PipelineStageSlot("a", "source", InputProfile(contract="Any")),
        PipelineStageSlot("b", "consume", InputProfile(contract="Any"), external_inputs={}),
    ), (PipelineEdge("a", "out", "b", "input"), PipelineEdge("b", "out", "a", "unused")))
    with pytest.raises(ConfigurationError, match="cycle"):
        PipelineCombinationOracle(catalog, rules=()).plan(cyclic)


def test_pipeline_ranking_uses_only_reproducible_observations():
    oracle = PipelineCombinationOracle(_catalog(), rules=(), weights=OracleWeights())
    initial = oracle.plan(_blueprint())
    assert len(initial.compatible_combinations) == 2
    observations = []
    for index, item in enumerate(initial.compatible_combinations):
        observations.append(PipelineBenchmarkObservation(
            combination_id=item.combination.combination_id,
            quality=0.9 - index * 0.2, latency_ms=10 + index * 10,
            cost_per_1k=0.01 + index * 0.01, complexity_score=0.1 + index * 0.2,
            evolution_score=0.8 - index * 0.1, sample_count=5,
            dataset_fingerprint="sha256:dataset-v1", config_fingerprint=f"sha256:config-{index}",
            metric_sources={"quality": "test-evaluator-v1", "latency_ms": "perf_counter",
                "cost_per_1k": "test-cost-model-v1", "complexity_score": "reviewed-complexity-model-v1",
                "evolution_score": "test-evolution-evaluator-v1"}, runtime_environment="test-runtime-v1",
        ))
    ranked = oracle.plan(_blueprint(), observations=observations)
    assert len(ranked.ranked) == 2
    assert ranked.ranked[0].score is not None
    assert ranked.ranked[0].benchmark.quality == 0.9
    json.dumps(ranked.to_dict(), allow_nan=False)


def test_pipeline_ranking_rejects_unknown_and_duplicate_observations():
    oracle = PipelineCombinationOracle(_catalog(), rules=())
    report = oracle.plan(_blueprint())
    item = report.compatible_combinations[0].combination
    obs = PipelineBenchmarkObservation(item.combination_id, .8, 10, .01, .2, .5, 1,
        "sha256:ds", "sha256:cfg", {"quality": "q", "latency_ms": "timer", "cost_per_1k": "cost",
        "complexity_score": "review", "evolution_score": "eval"}, runtime_environment="test-runtime-v1")
    with pytest.raises(ConfigurationError, match="Duplicate observation"):
        oracle.plan(_blueprint(), observations=[obs, obs])
    bad = PipelineBenchmarkObservation("sha256:not-a-combination", .8, 10, .01, .2, .5, 1,
        "sha256:ds", "sha256:cfg", obs.metric_sources, runtime_environment="test-runtime-v1")
    with pytest.raises(ConfigurationError, match="unknown/incompatible"):
        oracle.plan(_blueprint(), observations=[bad])


def test_pipeline_search_is_bounded_and_reports_truncation():
    report = PipelineCombinationOracle(_catalog(), rules=(), max_combinations=1).plan(_blueprint())
    assert len(report.compatible_combinations) == 1
    assert report.truncated is True


def test_pipeline_oracle_cli_reads_explicit_port_contracts_and_emits_json(tmp_path, capsys):
    from rcag.cli import main
    fixture = tmp_path / "blueprint.json"
    fixture.write_text(json.dumps({
        "pipeline_id": "cli_demo",
        "slots": [{
            "slot_id": "normalize", "stage_type": "transform",
            "profile": {"contract": "Text", "data_kind": "text", "requires_local": True},
            "external_inputs": {"text": {"kind": "Text", "version": "1"}},
        }], "edges": [],
    }), encoding="utf-8")
    assert main(["oracle-pipeline", str(fixture)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pipeline_id"] == "cli_demo"
    assert payload["compatible_count"] >= 1
    assert payload["ranked_count"] == 0
    assert payload["compatible_combinations"][0]["score"] is None


def test_multi_input_stage_requires_each_port_to_be_explicitly_connected():
    catalog = _catalog()
    catalog.register(StageMethod("consume", "pair", {
        "left": PortContract("Text"), "right": PortContract("Text")},
        {"out": PortContract("Text")},
        processor=lambda ports, config, context: {"out": ports["left"] + ports["right"]},
        capabilities=frozenset({"local"}), complexity_class="O(n)", cost_model="local",
        data_kinds=frozenset({"text"}), quality_metrics=frozenset({"exact_match"}), built_in=True))
    missing = PipelineBlueprint("pair_demo", (
        PipelineStageSlot("producer", "source", InputProfile(contract="Any")),
        PipelineStageSlot("pairer", "consume", InputProfile(contract="Any")),
    ), (PipelineEdge("producer", "out", "pairer", "left"),))
    report = PipelineCombinationOracle(catalog, rules=()).plan(missing)
    assert not any(d.combination.methods["pairer"] == "consume/pair" for d in report.compatible_combinations)
    assert any(e.candidate_id == "consume/pair" and "right" in e.reason for e in report.exclusions)

    supplied = PipelineBlueprint("pair_demo", (
        PipelineStageSlot("producer", "source", InputProfile(contract="Any")),
        PipelineStageSlot("pairer", "consume", InputProfile(contract="Any"),
                           external_inputs={"right": PortContract("Text")}),
    ), (PipelineEdge("producer", "out", "pairer", "left"),))
    report2 = PipelineCombinationOracle(catalog, rules=()).plan(supplied)
    assert any(d.combination.methods["pairer"] == "consume/pair" for d in report2.compatible_combinations)


def test_pipeline_observations_must_be_comparable():
    oracle = PipelineCombinationOracle(_catalog(), rules=())
    combos = oracle.plan(_blueprint()).compatible_combinations
    if len(combos) < 2:
        pytest.skip("Fixture has fewer than two compatible method combinations")
    def observation(item, dataset, source="quality-v1", environment="python-test"):
        return PipelineBenchmarkObservation(item.combination.combination_id, .8, 10, .01, .2, .5, 3,
            dataset, "sha256:cfg", {"quality": source, "latency_ms": "timer-v1", "cost_per_1k": "cost-v1",
            "complexity_score": "complexity-v1", "evolution_score": "evolution-v1"}, runtime_environment=environment)
    with pytest.raises(ConfigurationError, match="same dataset fingerprint"):
        oracle.plan(_blueprint(), observations=[observation(combos[0], "sha256:a"), observation(combos[1], "sha256:b")])
    with pytest.raises(ConfigurationError, match="identical metric evaluator provenance"):
        oracle.plan(_blueprint(), observations=[observation(combos[0], "sha256:a"), observation(combos[1], "sha256:a", source="quality-v2")])


def test_rank_with_runner_requires_real_complete_observations_and_exact_ids():
    oracle = PipelineCombinationOracle(_catalog(), rules=())
    blueprint = _blueprint()
    initial = oracle.plan(blueprint)
    def runner(combination):
        return PipelineBenchmarkObservation(
            combination_id=combination.combination_id, quality=.8, latency_ms=10,
            cost_per_1k=.01, complexity_score=.2, evolution_score=.6, sample_count=2,
            dataset_fingerprint="sha256:fixed-dataset", config_fingerprint="sha256:" + combination.combination_id[-8:],
            metric_sources={"quality": "q-v1", "latency_ms": "timer-v1", "cost_per_1k": "cost-v1",
                "complexity_score": "complexity-v1", "evolution_score": "evolution-v1"},
            runtime_environment="test-runtime-v1")
    report = oracle.rank_with_runner(blueprint, runner)
    assert len(report.ranked) == len(initial.compatible_combinations)
    assert all(item.benchmark is not None for item in report.ranked)
    with pytest.raises(ConfigurationError, match="Benchmark runner returned"):
        oracle.rank_with_runner(blueprint, lambda combination: PipelineBenchmarkObservation(
            "wrong-id", .8, 10, .01, .2, .6, 2, "sha256:ds", "sha256:cfg",
            {"quality": "q", "latency_ms": "timer", "cost_per_1k": "cost",
             "complexity_score": "complexity", "evolution_score": "evolution"}, runtime_environment="test-runtime-v1"))


def test_combination_fingerprint_changes_when_profile_or_external_contract_changes():
    oracle = PipelineCombinationOracle(_catalog(), rules=())
    first = oracle.plan(_blueprint()).compatible_combinations[0].combination.combination_id
    changed_profile = PipelineBlueprint("demo", (
        PipelineStageSlot("produce", "source", InputProfile(contract="Any", data_kind="different")),
        PipelineStageSlot("consume", "consume", InputProfile(contract="Any")),
    ), _blueprint().edges)
    second = oracle.plan(changed_profile).compatible_combinations[0].combination.combination_id
    assert first != second


def test_duplicate_upstream_edges_to_same_input_are_rejected():
    blueprint = PipelineBlueprint("dup", (
        PipelineStageSlot("a", "source", InputProfile(contract="Any")),
        PipelineStageSlot("b", "source", InputProfile(contract="Any")),
        PipelineStageSlot("c", "consume", InputProfile(contract="Any")),
    ), (PipelineEdge("a", "out", "c", "input"), PipelineEdge("b", "out", "c", "input")))
    with pytest.raises(ConfigurationError, match="multiple upstream edges"):
        PipelineCombinationOracle(_catalog(), rules=()).plan(blueprint)


def test_exact_search_limit_does_not_mark_truncated_if_search_exhausts_at_limit():
    oracle = PipelineCombinationOracle(_catalog(), rules=())
    full = oracle.plan(_blueprint())
    limited = PipelineCombinationOracle(_catalog(), rules=(), max_combinations=len(full.compatible_combinations)).plan(_blueprint())
    assert len(limited.compatible_combinations) == len(full.compatible_combinations)
    assert limited.truncated is False


def test_exclusion_report_signals_when_diagnostics_are_capped():
    report = PipelineCombinationOracle(_catalog(), rules=(), max_exclusions=1).plan(_blueprint())
    assert len(report.exclusions) == 1
    assert report.exclusions_truncated is True
    assert report.to_dict()["exclusions_truncated"] is True
