import json
import time

import pytest

from rcag.core import ConfigurationError
from rcag.oracle import InputProfile, OracleWeights
from rcag.oracle_pipeline import (
    PipelineBlueprint, PipelineCombinationOracle, PipelineEdge,
    PipelineStageSlot,
)
from rcag.oracle_pipeline_benchmark import PipelineBenchmarkCase, PipelineBenchmarkHarness
from rcag.contracts.dynamic import PortContract
from rcag.stages.catalog import StageCatalog, StageMethod


def catalog_and_blueprint():
    catalog = StageCatalog()
    catalog.register(StageMethod("source", "alpha", {}, {"out": PortContract("Text")},
        processor=lambda ports, config, context: {"out": "alpha"}, capabilities=frozenset({"local"}),
        complexity_class="O(1)", cost_model="local", data_kinds=frozenset({"text"}),
        quality_metrics=frozenset({"exact_match"}), built_in=True))
    catalog.register(StageMethod("source", "beta", {}, {"out": PortContract("Text")},
        processor=lambda ports, config, context: {"out": "beta"}, capabilities=frozenset({"local"}),
        complexity_class="O(1)", cost_model="local", data_kinds=frozenset({"text"}),
        quality_metrics=frozenset({"exact_match"}), built_in=True))
    catalog.register(StageMethod("sink", "consume", {"input": PortContract("Text")}, {"out": PortContract("Text")},
        processor=lambda ports, config, context: {"out": ports["input"]}, capabilities=frozenset({"local"}),
        complexity_class="O(n)", cost_model="local", data_kinds=frozenset({"text"}),
        quality_metrics=frozenset({"exact_match"}), built_in=True))
    blueprint = PipelineBlueprint("benchmark-demo", (
        PipelineStageSlot("source", "source", InputProfile(contract="Any")),
        PipelineStageSlot("sink", "sink", InputProfile(contract="Any")),
    ), (PipelineEdge("source", "out", "sink", "input"),))
    return catalog, blueprint


def evaluators():
    return dict(
        quality_evaluator=lambda combo, case, out: 1.0 if out["answer"] == case.expected_output else 0.0,
        cost_evaluator=lambda combo, case, out, latency: 0.002,
        complexity_evaluator=lambda combo, case, out: 0.2 if combo.methods["source"].endswith("alpha") else 0.4,
        evolution_evaluator=lambda combo, case, out: 0.7,
        metric_sources={"quality": "exact-match-v1", "latency_ms": "perf-counter-v1",
            "cost_per_1k": "fixed-cost-model-v1", "complexity_score": "reviewed-complexity-v1",
            "evolution_score": "regression-evaluator-v1"},
    )


def test_pipeline_harness_executes_whole_combinations_and_ranks_reproducibly():
    catalog, blueprint = catalog_and_blueprint()
    oracle = PipelineCombinationOracle(catalog, rules=(), weights=OracleWeights())
    cases = [PipelineBenchmarkCase("case-1", {"query": "hi"}, "sha256:dataset-v1", expected_output="alpha")]
    calls = []

    def runner(combo, inputs, case, execution_id):
        calls.append((combo.combination_id, execution_id))
        # A tiny complete-pipeline runner: source choice feeds sink output.
        source_value = "alpha" if combo.methods["source"].endswith("alpha") else "beta"
        return {"answer": source_value, "trace_id": execution_id}

    harness = PipelineBenchmarkHarness(oracle, repeats=2, warmups=1, **evaluators())
    report = harness.run(blueprint, cases, runner=runner)
    assert len(calls) == 6  # two combinations * (one warmup + two measurements)
    assert len(report.candidates) == 2
    assert all(item.status == "measured" and item.sample_count == 2 for item in report.candidates)
    assert len(report.oracle_report.ranked) == 2
    assert report.oracle_report.ranked[0].benchmark.quality == 1.0
    json.dumps(report.to_dict(), allow_nan=False)


def test_missing_evaluator_produces_partial_measurement_not_fake_rank():
    catalog, blueprint = catalog_and_blueprint()
    oracle = PipelineCombinationOracle(catalog, rules=())
    options = evaluators()
    options.pop("evolution_evaluator")
    options["metric_sources"].pop("evolution_score")
    harness = PipelineBenchmarkHarness(oracle, repeats=1, warmups=0, **options)
    report = harness.run(blueprint, [PipelineBenchmarkCase("c", {}, "sha256:ds")],
        runner=lambda combo, inputs, case, run_id: {"answer": "alpha"})
    assert all(item.status == "measured_partial" for item in report.candidates)
    assert all("evolution_score" in item.missing_metrics for item in report.candidates)
    assert report.oracle_report.ranked == ()
    assert report.to_dict()["summary"]["measured_but_unranked"] == 2


def test_runner_failure_is_recorded_and_other_combinations_continue():
    catalog, blueprint = catalog_and_blueprint()
    harness = PipelineBenchmarkHarness(PipelineCombinationOracle(catalog, rules=()), repeats=1, warmups=0, **evaluators())
    def runner(combo, inputs, case, run_id):
        if combo.methods["source"].endswith("beta"):
            raise RuntimeError("intentional test failure")
        return {"answer": "alpha"}
    report = harness.run(blueprint, [PipelineBenchmarkCase("c", {}, "sha256:ds")], runner=runner)
    failed = [item for item in report.candidates if item.status == "failed"]
    assert len(failed) == 1 and failed[0].error_type == "RuntimeError"
    assert "intentional test failure" in failed[0].error
    assert len(report.candidates) == 2


def test_runner_output_and_output_validator_are_enforced():
    catalog, blueprint = catalog_and_blueprint()
    harness = PipelineBenchmarkHarness(PipelineCombinationOracle(catalog, rules=()), repeats=1, warmups=0,
        output_validator=lambda combo, case, output: (_ for _ in ()).throw(ConfigurationError("contract invalid")),
        **evaluators())
    report = harness.run(blueprint, [PipelineBenchmarkCase("c", {}, "sha256:ds")],
        runner=lambda combo, inputs, case, run_id: {"answer": "alpha"})
    assert all(item.status == "failed" and item.error == "contract invalid" for item in report.candidates)


def test_invocation_bound_rejects_unbounded_work_before_running():
    catalog, blueprint = catalog_and_blueprint()
    called = []
    harness = PipelineBenchmarkHarness(PipelineCombinationOracle(catalog, rules=()), repeats=2, warmups=1,
        max_total_invocations=2, **evaluators())
    with pytest.raises(ConfigurationError, match="exceeding max_total_invocations"):
        harness.run(blueprint, [PipelineBenchmarkCase("c", {}, "sha256:ds")],
            runner=lambda *args: called.append(args) or {"answer": "alpha"})
    assert called == []


def test_invalid_evaluator_value_fails_candidate_without_fake_observation():
    catalog, blueprint = catalog_and_blueprint()
    options = evaluators()
    options["quality_evaluator"] = lambda combo, case, output: float("nan")
    harness = PipelineBenchmarkHarness(PipelineCombinationOracle(catalog, rules=()), repeats=1, warmups=0, **options)
    report = harness.run(blueprint, [PipelineBenchmarkCase("c", {}, "sha256:ds")],
        runner=lambda combo, inputs, case, run_id: {"answer": "alpha"})
    assert all(item.status == "failed" and item.error_type == "ConfigurationError" for item in report.candidates)
    assert report.oracle_report.ranked == ()


def test_one_observation_is_not_given_a_synthetic_comparative_score():
    catalog, blueprint = catalog_and_blueprint()
    oracle = PipelineCombinationOracle(catalog, rules=())
    initial = oracle.plan(blueprint)
    combo = initial.compatible_combinations[0].combination
    from rcag.oracle_pipeline import PipelineBenchmarkObservation
    obs = PipelineBenchmarkObservation(combo.combination_id, .9, 10, .01, .2, .7, 2, "sha256:ds", "sha256:cfg",
        {"quality": "q-v1", "latency_ms": "timer-v1", "cost_per_1k": "cost-v1", "complexity_score": "cx-v1", "evolution_score": "ev-v1"},
        runtime_environment="test-env")
    report = oracle.plan(blueprint, observations=[obs])
    assert report.ranked == ()
    assert report.to_dict()["measured_unranked_count"] == 1


def test_fail_fast_marks_unrun_combinations_explicitly():
    catalog, blueprint = catalog_and_blueprint()
    harness = PipelineBenchmarkHarness(PipelineCombinationOracle(catalog, rules=()), repeats=1, warmups=0,
        fail_fast=True, **evaluators())
    calls = []
    def runner(combo, inputs, case, run_id):
        calls.append(combo.combination_id)
        raise RuntimeError("stop")
    report = harness.run(blueprint, [PipelineBenchmarkCase("c", {}, "sha256:ds")], runner=runner)
    assert len(calls) == 1
    assert sum(x.status == "failed" for x in report.candidates) == 1
    assert sum(x.status == "not_run_fail_fast" for x in report.candidates) == 1


def test_runner_config_changes_reproducibility_fingerprint():
    catalog, blueprint = catalog_and_blueprint()
    harness = PipelineBenchmarkHarness(PipelineCombinationOracle(catalog, rules=()), repeats=1, warmups=0, **evaluators())
    case = [PipelineBenchmarkCase("c", {}, "sha256:ds")]
    runner = lambda combo, inputs, case, run_id: {"answer": "alpha"}
    first = harness.run(blueprint, case, runner=runner, runner_config={"seed": 1})
    second = harness.run(blueprint, case, runner=runner, runner_config={"seed": 2})
    first_fp = {x.combination_id: x.config_fingerprint for x in first.candidates}
    second_fp = {x.combination_id: x.config_fingerprint for x in second.candidates}
    assert first_fp.keys() == second_fp.keys()
    assert all(first_fp[key] != second_fp[key] for key in first_fp)


def test_catalog_runner_executes_registered_processors_and_checks_port_contracts():
    from rcag.oracle_pipeline_runner import CatalogPipelineRunner
    catalog, blueprint = catalog_and_blueprint()
    oracle = PipelineCombinationOracle(catalog, rules=())
    harness = PipelineBenchmarkHarness(oracle, repeats=1, warmups=0, **evaluators())
    cases = [PipelineBenchmarkCase("c", {}, "sha256:ds", expected_output="alpha")]
    runner = CatalogPipelineRunner(blueprint, catalog=catalog)
    def adapted_runner(combo, inputs, case, execution_id):
        output = runner(combo, inputs, case, execution_id)
        return {"answer": output["sink.out"]}
    report = harness.run(blueprint, cases, runner=adapted_runner,
        runner_config={"runner": "CatalogPipelineRunner", "stage_configs": {}})
    assert len(report.oracle_report.ranked) == 2
    assert any(x.quality == 1.0 for x in report.candidates)


def test_catalog_runner_requires_namespaced_external_inputs_and_validates_outputs():
    from rcag.oracle_pipeline_runner import CatalogPipelineRunner
    catalog, blueprint = catalog_and_blueprint()
    # Make a one-slot blueprint whose external Text input is explicit.
    from rcag.oracle_pipeline import PipelineStageSlot
    input_blueprint = PipelineBlueprint("external-demo", (
        PipelineStageSlot("sink", "sink", InputProfile(contract="Any"),
            external_inputs={"input": PortContract("Text")}),
    ), ())
    combo = PipelineCombinationOracle(catalog, rules=()).plan(input_blueprint).compatible_combinations[0].combination
    runner = CatalogPipelineRunner(input_blueprint, catalog=catalog)
    with pytest.raises(ConfigurationError, match="Missing external pipeline input"):
        runner(combo, {}, PipelineBenchmarkCase("c", {}, "sha256:ds"), "exec-1")
    result = runner(combo, {"sink.input": "hello"}, PipelineBenchmarkCase("c", {}, "sha256:ds"), "exec-2")
    assert result == {"sink.out": "hello"}
