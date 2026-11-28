"""Repeatable end-to-end benchmark harness for trusted Pipeline runners.

The harness owns repetition, timing, metric validation, provenance and report
construction. It never executes code from a PipelineBlueprint: callers must pass
an explicitly trusted runner that executes the selected combination in the
intended runtime (ideally an isolated worker with a deadline).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import statistics
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .core import ConfigurationError
from .oracle_pipeline import (
    PipelineBenchmarkObservation,
    PipelineBlueprint,
    PipelineCombination,
    PipelineCombinationOracle,
    PipelineOracleReport,
)

QualityEvaluator = Callable[[PipelineCombination, "PipelineBenchmarkCase", Mapping[str, Any]], float]
CostEvaluator = Callable[[PipelineCombination, "PipelineBenchmarkCase", Mapping[str, Any], float], float]
ScoreEvaluator = Callable[[PipelineCombination, "PipelineBenchmarkCase", Mapping[str, Any]], float]
OutputValidator = Callable[[PipelineCombination, "PipelineBenchmarkCase", Mapping[str, Any]], None]


def _fingerprint(value: Any) -> str:
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Benchmark configuration must be finite JSON data: {exc}") from exc
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _finite(value: Any, name: str, *, score: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ConfigurationError(f"{name} evaluator must return a finite number")
    result = float(value)
    if score and not 0.0 <= result <= 1.0:
        raise ConfigurationError(f"{name} evaluator must return a score in [0, 1]")
    if not score and result < 0:
        raise ConfigurationError(f"{name} evaluator must be non-negative")
    return result


def _percentile95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


@dataclass(frozen=True)
class PipelineBenchmarkCase:
    """One deterministic case; all cases in a run share one dataset fingerprint."""
    case_id: str
    input_ports: Mapping[str, Any]
    dataset_fingerprint: str
    expected_output: Any = None
    units: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ConfigurationError("PipelineBenchmarkCase.case_id is required")
        if not isinstance(self.input_ports, Mapping) or any(not isinstance(k, str) or not k for k in self.input_ports):
            raise ConfigurationError("PipelineBenchmarkCase.input_ports must be a string-keyed mapping")
        if not isinstance(self.dataset_fingerprint, str) or not self.dataset_fingerprint.strip():
            raise ConfigurationError("PipelineBenchmarkCase.dataset_fingerprint is required")
        if type(self.units) is not int or self.units < 1:
            raise ConfigurationError("PipelineBenchmarkCase.units must be a positive integer")
        object.__setattr__(self, "input_ports", dict(self.input_ports))


@dataclass(frozen=True)
class PipelineCandidateBenchmarkResult:
    combination_id: str
    methods: Mapping[str, str]
    status: str
    sample_count: int = 0
    latency_median_ms: float | None = None
    latency_p95_ms: float | None = None
    quality: float | None = None
    cost_per_1k: float | None = None
    complexity_score: float | None = None
    evolution_score: float | None = None
    dataset_fingerprint: str | None = None
    config_fingerprint: str | None = None
    metric_sources: Mapping[str, str] = field(default_factory=dict)
    missing_metrics: tuple[str, ...] = ()
    error_type: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["missing_metrics"] = list(self.missing_metrics)
        value["methods"] = dict(self.methods)
        value["metric_sources"] = dict(self.metric_sources)
        return value


@dataclass(frozen=True)
class PipelineBenchmarkRunReport:
    pipeline_id: str
    dataset_fingerprint: str
    oracle_report: PipelineOracleReport
    candidates: tuple[PipelineCandidateBenchmarkResult, ...]
    repeats: int
    warmups: int
    runtime_environment: str
    harness_version: str = "1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_benchmark_harness_version": self.harness_version,
            "pipeline_id": self.pipeline_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "repeats": self.repeats,
            "warmups": self.warmups,
            "runtime_environment": self.runtime_environment,
            "candidate_results": [item.to_dict() for item in self.candidates],
            "oracle_ranking": self.oracle_report.to_dict(),
            "summary": {
                "combinations_attempted": len(self.candidates),
                "successful": sum(x.sample_count > 0 and x.status in {"measured", "measured_partial"} for x in self.candidates),
                "failed": sum(x.status == "failed" for x in self.candidates),
                "partial": sum(x.status == "measured_partial" for x in self.candidates),
                "ranked": len(self.oracle_report.ranked),
                "unranked": len(self.oracle_report.compatible_combinations) - len(self.oracle_report.ranked),
                "measured_but_unranked": sum(x.status in {"measured", "measured_partial"} and
                    x.combination_id not in {d.combination.combination_id for d in self.oracle_report.ranked}
                    for x in self.candidates),
                "not_fully_measured": sum(x.status != "measured" for x in self.candidates),
                "not_run": sum(x.status == "not_run_fail_fast" for x in self.candidates),
            },
        }


class PipelineBenchmarkHarness:
    """Benchmark complete compatible Pipeline combinations via a trusted runner.

    The runner signature is ``runner(combination, input_ports, case, execution_id)``
    and must execute the complete Pipeline, not a single Stage. It returns a
    mapping of final outputs. For hard isolation/timeouts, the runner should
    dispatch into a supervised worker; this class measures time but cannot
    forcibly interrupt arbitrary synchronous Python callbacks.

    All four evaluators are required for ranking. Quality, complexity and
    evolution evaluators return scores in [0, 1]. Cost returns cost per 1,000
    input units in the configured currency/unit. Evaluator provenance strings
    are mandatory and included in each observation.
    """
    REQUIRED_METRICS = ("quality", "cost_per_1k", "complexity_score", "evolution_score")

    def __init__(self, oracle: PipelineCombinationOracle | None = None, *, repeats: int = 3,
                 warmups: int = 1, max_total_invocations: int = 100_000,
                 quality_evaluator: QualityEvaluator | None = None,
                 cost_evaluator: CostEvaluator | None = None,
                 complexity_evaluator: ScoreEvaluator | None = None,
                 evolution_evaluator: ScoreEvaluator | None = None,
                 metric_sources: Mapping[str, str] | None = None,
                 output_validator: OutputValidator | None = None,
                 runtime_environment: str | None = None,
                 fail_fast: bool = False):
        if type(repeats) is not int or not 1 <= repeats <= 100:
            raise ConfigurationError("repeats must be an integer in 1..100")
        if type(warmups) is not int or not 0 <= warmups <= 20:
            raise ConfigurationError("warmups must be an integer in 0..20")
        if type(max_total_invocations) is not int or max_total_invocations < 1:
            raise ConfigurationError("max_total_invocations must be a positive integer")
        self.oracle = oracle or PipelineCombinationOracle()
        self.repeats, self.warmups = repeats, warmups
        self.max_total_invocations = max_total_invocations
        self.quality_evaluator, self.cost_evaluator = quality_evaluator, cost_evaluator
        self.complexity_evaluator, self.evolution_evaluator = complexity_evaluator, evolution_evaluator
        self.metric_sources = dict(metric_sources or {})
        self.output_validator = output_validator
        self.runtime_environment = runtime_environment or f"python-{platform.python_version()}-{platform.system().lower()}-{platform.machine()}"
        if not isinstance(self.runtime_environment, str) or not self.runtime_environment.strip():
            raise ConfigurationError("runtime_environment must be a non-empty reproducibility label")
        if type(fail_fast) is not bool:
            raise ConfigurationError("fail_fast must be a boolean")
        self.fail_fast = fail_fast
        required_sources = {"latency_ms"}
        evaluator_by_metric = {
            "quality": quality_evaluator, "cost_per_1k": cost_evaluator,
            "complexity_score": complexity_evaluator, "evolution_score": evolution_evaluator,
        }
        for metric, evaluator in evaluator_by_metric.items():
            if evaluator is not None:
                required_sources.add(metric)
        for metric in required_sources:
            source = self.metric_sources.get(metric)
            if not isinstance(source, str) or not source.strip():
                raise ConfigurationError(f"metric_sources must provide a non-empty provenance string for '{metric}'")
        unknown_sources = set(self.metric_sources) - {"quality", "latency_ms", "cost_per_1k", "complexity_score", "evolution_score"}
        if unknown_sources:
            raise ConfigurationError(f"Unknown metric source keys: {sorted(unknown_sources)}")

    def run(self, blueprint: PipelineBlueprint, cases: Sequence[PipelineBenchmarkCase], *,
            runner: Callable[[PipelineCombination, Mapping[str, Any], PipelineBenchmarkCase, str], Mapping[str, Any]],
            combination_ids: Sequence[str] | None = None,
            runner_config: Mapping[str, Any] | None = None) -> PipelineBenchmarkRunReport:
        if not callable(runner):
            raise ConfigurationError("runner must be callable and trusted by the application")
        cases = tuple(cases)
        if not cases:
            raise ConfigurationError("At least one pipeline benchmark case is required")
        if any(not isinstance(case, PipelineBenchmarkCase) for case in cases):
            raise ConfigurationError("cases must contain PipelineBenchmarkCase instances")
        case_ids = [case.case_id for case in cases]
        if len(case_ids) != len(set(case_ids)):
            raise ConfigurationError("Pipeline benchmark case IDs must be unique")
        datasets = {case.dataset_fingerprint for case in cases}
        if len(datasets) != 1:
            raise ConfigurationError("All cases must share one dataset fingerprint")
        dataset_fingerprint = next(iter(datasets))

        runner_config = dict(runner_config or {})
        # Validate this before executing any potentially expensive candidate.
        _fingerprint(runner_config)
        plan = self.oracle.plan(blueprint)
        requested_ids = tuple(combination_ids) if combination_ids is not None else None
        if requested_ids is not None and len(set(requested_ids)) != len(requested_ids):
            raise ConfigurationError("combination_ids must not contain duplicates")
        selected_ids = set(requested_ids) if requested_ids is not None else None
        known = {d.combination.combination_id for d in plan.compatible_combinations}
        if selected_ids is not None and selected_ids - known:
            raise ConfigurationError(f"Unknown/incompatible combination IDs: {sorted(selected_ids - known)}")
        selected = [d.combination for d in plan.compatible_combinations
                    if selected_ids is None or d.combination.combination_id in selected_ids]
        invocation_bound = len(selected) * len(cases) * (self.repeats + self.warmups)
        if invocation_bound > self.max_total_invocations:
            raise ConfigurationError(
                f"Benchmark requires up to {invocation_bound} runner invocations, exceeding "
                f"max_total_invocations={self.max_total_invocations}; select fewer combinations/cases or raise the explicit bound")

        results: list[PipelineCandidateBenchmarkResult] = []
        observations: list[PipelineBenchmarkObservation] = []
        evaluator_map = {
            "quality": self.quality_evaluator,
            "cost_per_1k": self.cost_evaluator,
            "complexity_score": self.complexity_evaluator,
            "evolution_score": self.evolution_evaluator,
        }
        missing_metrics = tuple(name for name, fn in evaluator_map.items() if fn is None)
        for combination_index, combination in enumerate(selected):
            times: list[float] = []
            qualities: list[float] = []
            costs: list[float] = []
            complexities: list[float] = []
            evolutions: list[float] = []
            config_fingerprint = _fingerprint({"pipeline_id": blueprint.pipeline_id,
                "combination_id": combination.combination_id, "methods": dict(combination.methods),
                "runner_config": runner_config, "dataset_fingerprint": dataset_fingerprint,
                "case_ids": case_ids, "repeats": self.repeats, "warmups": self.warmups,
                "metric_sources": self.metric_sources, "runtime_environment": self.runtime_environment})
            failure: Exception | None = None
            try:
                for case in cases:
                    for warmup_index in range(self.warmups):
                        run_id = f"oracle-warmup-{uuid.uuid4().hex}"
                        warm_output = runner(combination, copy.deepcopy(dict(case.input_ports)), case, run_id)
                        self._validate_output(combination, case, warm_output)
                        if self.output_validator is not None:
                            self.output_validator(combination, case, warm_output)
                    for repeat_index in range(self.repeats):
                        run_id = f"oracle-bench-{uuid.uuid4().hex}"
                        run_inputs = copy.deepcopy(dict(case.input_ports))
                        started = time.perf_counter()
                        output = runner(combination, run_inputs, case, run_id)
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        self._validate_output(combination, case, output)
                        if self.output_validator is not None:
                            self.output_validator(combination, case, output)
                        times.append(elapsed_ms)
                        if self.quality_evaluator is not None:
                            qualities.append(_finite(self.quality_evaluator(combination, case, output), "quality", score=True))
                        if self.cost_evaluator is not None:
                            costs.append(_finite(self.cost_evaluator(combination, case, output, elapsed_ms), "cost_per_1k"))
                        if self.complexity_evaluator is not None:
                            complexities.append(_finite(self.complexity_evaluator(combination, case, output), "complexity_score", score=True))
                        if self.evolution_evaluator is not None:
                            evolutions.append(_finite(self.evolution_evaluator(combination, case, output), "evolution_score", score=True))
            except Exception as exc:
                failure = exc
            if failure is not None:
                results.append(PipelineCandidateBenchmarkResult(
                    combination.combination_id, dict(combination.methods), "failed", sample_count=len(times),
                    latency_median_ms=statistics.median(times) if times else None,
                    latency_p95_ms=_percentile95(times) if times else None,
                    dataset_fingerprint=dataset_fingerprint, config_fingerprint=config_fingerprint,
                    metric_sources=dict(self.metric_sources), missing_metrics=self.REQUIRED_METRICS,
                    error_type=type(failure).__name__, error=str(failure)[:1000]))
                if self.fail_fast:
                    for pending in selected[combination_index + 1:]:
                        results.append(PipelineCandidateBenchmarkResult(
                            pending.combination_id, dict(pending.methods), "not_run_fail_fast",
                            dataset_fingerprint=dataset_fingerprint,
                            config_fingerprint=_fingerprint({"pipeline_id": blueprint.pipeline_id,
                                "combination_id": pending.combination_id, "methods": dict(pending.methods),
                                "runner_config": runner_config, "dataset_fingerprint": dataset_fingerprint,
                                "case_ids": case_ids, "repeats": self.repeats, "warmups": self.warmups,
                                "metric_sources": self.metric_sources, "runtime_environment": self.runtime_environment}),
                            metric_sources=dict(self.metric_sources), missing_metrics=self.REQUIRED_METRICS,
                            error="Not run because an earlier combination failed and fail_fast=True"))
                    break
                continue

            metric_values = {
                "quality": statistics.fmean(qualities) if qualities else None,
                "cost_per_1k": statistics.fmean(costs) if costs else None,
                "complexity_score": statistics.fmean(complexities) if complexities else None,
                "evolution_score": statistics.fmean(evolutions) if evolutions else None,
            }
            still_missing = tuple(name for name, value in metric_values.items() if value is None)
            status = "measured" if not still_missing else "measured_partial"
            median = statistics.median(times)
            p95 = _percentile95(times)
            result = PipelineCandidateBenchmarkResult(
                combination.combination_id, dict(combination.methods), status, len(times), median, p95,
                metric_values["quality"], metric_values["cost_per_1k"], metric_values["complexity_score"],
                metric_values["evolution_score"], dataset_fingerprint, config_fingerprint,
                dict(self.metric_sources), still_missing)
            results.append(result)
            if not still_missing:
                source_map = {key: self.metric_sources[key] for key in
                    ("quality", "latency_ms", "cost_per_1k", "complexity_score", "evolution_score")}
                observations.append(PipelineBenchmarkObservation(
                    combination_id=combination.combination_id,
                    quality=metric_values["quality"], latency_ms=median,
                    cost_per_1k=metric_values["cost_per_1k"], complexity_score=metric_values["complexity_score"],
                    evolution_score=metric_values["evolution_score"], sample_count=len(times),
                    dataset_fingerprint=dataset_fingerprint, config_fingerprint=config_fingerprint,
                    metric_sources=source_map, latency_p95_ms=p95, runtime_environment=self.runtime_environment))

        oracle_report = self.oracle.plan(blueprint, observations=observations)
        return PipelineBenchmarkRunReport(blueprint.pipeline_id, dataset_fingerprint, oracle_report,
            tuple(results), self.repeats, self.warmups, self.runtime_environment)

    @staticmethod
    def _validate_output(combination: PipelineCombination, case: PipelineBenchmarkCase, output: Any) -> None:
        if not isinstance(output, Mapping):
            raise ConfigurationError(
                f"Runner for combination {combination.combination_id} case {case.case_id} must return a mapping of final outputs")
        if any(not isinstance(key, str) or not key.strip() for key in output):
            raise ConfigurationError("Pipeline runner output keys must be non-empty strings")
