"""Repeatable benchmark execution for trusted registered Stage methods.

The harness measures execution and validates contracts itself. Quality, cost,
complexity and evolution scores must come from explicitly supplied evaluators;
missing evaluators yield partial measurements and never fabricated ranking scores.
Only trusted processors already registered in StageCatalog are executed.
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
from .oracle import (
    BenchmarkObservation,
    InputProfile,
    OracleCandidate,
    OracleReport,
    StageOracle,
)

MetricEvaluator = Callable[[OracleCandidate, "BenchmarkCase", Mapping[str, Any]], float]
CostEvaluator = Callable[[OracleCandidate, "BenchmarkCase", Mapping[str, Any], float], float]
ContextFactory = Callable[[OracleCandidate, "BenchmarkCase", str], Any]


def _fingerprint(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Benchmark config must be JSON-serializable for fingerprinting: {exc}") from exc
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _score(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
        raise ConfigurationError(f"{name} evaluator must return a finite score in [0, 1]")
    return float(value)


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    # Nearest-rank percentile is stable and does not require a large sample.
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    input_ports: Mapping[str, Any]
    dataset_fingerprint: str
    expected_output: Any = None

    def __post_init__(self):
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ConfigurationError("BenchmarkCase.case_id is required")
        if not isinstance(self.input_ports, Mapping) or any(not isinstance(k, str) or not k for k in self.input_ports):
            raise ConfigurationError("BenchmarkCase.input_ports must be a string-keyed mapping")
        if not isinstance(self.dataset_fingerprint, str) or not self.dataset_fingerprint.strip():
            raise ConfigurationError("BenchmarkCase.dataset_fingerprint is required")


@dataclass(frozen=True)
class CandidateBenchmarkResult:
    candidate_id: str
    status: str
    sample_count: int = 0
    latency_median_ms: float | None = None
    latency_p95_ms: float | None = None
    output_contract_passed: bool = False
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
        result = asdict(self)
        result["missing_metrics"] = list(self.missing_metrics)
        result["metric_sources"] = dict(self.metric_sources)
        return result


@dataclass(frozen=True)
class BenchmarkRunReport:
    stage_type: str
    dataset_fingerprint: str
    oracle_report: OracleReport
    candidates: tuple[CandidateBenchmarkResult, ...]
    harness_version: str = "1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_harness_version": self.harness_version,
            "stage_type": self.stage_type,
            "dataset_fingerprint": self.dataset_fingerprint,
            "candidate_results": [item.to_dict() for item in self.candidates],
            "ranking": self.oracle_report.to_dict(),
            "summary": {
                "executed": sum(x.sample_count > 0 for x in self.candidates),
                "failed": sum(x.status == "failed" for x in self.candidates),
                "partial": sum(x.status == "measured_partial" for x in self.candidates),
                "ranked": len(self.oracle_report.ranked),
                "unbenchmarked": len(self.oracle_report.unbenchmarked),
            },
        }


class StageBenchmarkHarness:
    """Run deterministic cases against eligible built-in/trusted Stage processors.

    A complete Oracle ranking requires all four evaluators. ``quality_evaluator``
    and ``evolution_evaluator`` should be grounded in an explicit evaluation
    protocol; ``cost_evaluator`` must use provider billing or a documented cost
    model; ``complexity_evaluator`` must state how the normalized score is derived.
    The harness itself never pretends elapsed time proves quality or Big-O.
    """

    REQUIRED_METRICS = ("quality", "cost_per_1k", "complexity_score", "evolution_score")

    def __init__(self, oracle: StageOracle | None = None, *, repeats: int = 3, warmups: int = 1,
                 quality_evaluator: MetricEvaluator | None = None,
                 cost_evaluator: CostEvaluator | None = None,
                 complexity_evaluator: MetricEvaluator | None = None,
                 evolution_evaluator: MetricEvaluator | None = None,
                 context_factory: ContextFactory | None = None,
                 allow_remote: bool = False, allow_side_effects: bool = False):
        if type(repeats) is not int or not 1 <= repeats <= 100:
            raise ConfigurationError("repeats must be an integer in 1..100")
        if type(warmups) is not int or not 0 <= warmups <= 20:
            raise ConfigurationError("warmups must be an integer in 0..20")
        self.oracle = oracle or StageOracle()
        self.repeats = repeats
        self.warmups = warmups
        self.quality_evaluator = quality_evaluator
        self.cost_evaluator = cost_evaluator
        self.complexity_evaluator = complexity_evaluator
        self.evolution_evaluator = evolution_evaluator
        self.context_factory = context_factory
        self.allow_remote = bool(allow_remote)
        self.allow_side_effects = bool(allow_side_effects)

    @staticmethod
    def _default_context(candidate: OracleCandidate, case: BenchmarkCase, execution_id: str):
        from .runtime.graph_runtime import TrustedExecutionContext
        return TrustedExecutionContext(
            stage_id=f"benchmark-{candidate.method}", execution_id=execution_id,
            inputs=dict(case.input_ports),
        )

    def run(self, stage_type: str, profile: InputProfile, cases: Sequence[BenchmarkCase], *,
            configs: Mapping[str, Mapping[str, Any]] | None = None,
            candidate_ids: Sequence[str] | None = None) -> BenchmarkRunReport:
        cases = tuple(cases)
        if not cases:
            raise ConfigurationError("At least one benchmark case is required")
        case_ids = [case.case_id for case in cases]
        if len(case_ids) != len(set(case_ids)):
            raise ConfigurationError("Benchmark case IDs must be unique")
        dataset_fingerprints = {case.dataset_fingerprint for case in cases}
        if len(dataset_fingerprints) != 1:
            raise ConfigurationError("All cases in one run must use the same dataset fingerprint")
        dataset_fingerprint = next(iter(dataset_fingerprints))
        preliminary = self.oracle.evaluate(stage_type, profile)
        known_ids = {d.candidate.candidate_id for d in preliminary.decisions}
        requested = set(candidate_ids) if candidate_ids is not None else set(known_ids)
        unknown = requested - known_ids
        if unknown:
            raise ConfigurationError(f"Unknown benchmark candidate IDs: {sorted(unknown)}")
        eligible_ids = {d.candidate.candidate_id for d in preliminary.eligible}
        selected = requested & eligible_ids
        config_map = dict(configs or {})
        unknown_configs = set(config_map) - known_ids
        if unknown_configs:
            raise ConfigurationError(f"Configs reference unknown candidates: {sorted(unknown_configs)}")

        results: list[CandidateBenchmarkResult] = []
        for decision in preliminary.decisions:
            cid = decision.candidate.candidate_id
            if cid in requested and not decision.eligible:
                results.append(CandidateBenchmarkResult(
                    cid, "excluded_by_oracle", dataset_fingerprint=dataset_fingerprint,
                    missing_metrics=self.REQUIRED_METRICS,
                    error="; ".join(decision.excluded_reasons)))
        observations: list[BenchmarkObservation] = []
        for decision in preliminary.eligible:
            candidate = decision.candidate
            cid = candidate.candidate_id
            if cid not in selected:
                continue
            spec = self.oracle.catalog.get((candidate.stage_type, candidate.method))
            config = dict(config_map.get(cid, {}))
            if "remote_endpoint" in candidate.capabilities and not self.allow_remote:
                results.append(CandidateBenchmarkResult(cid, "blocked_remote_policy", dataset_fingerprint=dataset_fingerprint,
                    missing_metrics=self.REQUIRED_METRICS, error="Remote execution requires allow_remote=True"))
                continue
            if "side_effecting" in candidate.capabilities and not self.allow_side_effects:
                results.append(CandidateBenchmarkResult(cid, "blocked_side_effect_policy", dataset_fingerprint=dataset_fingerprint,
                    missing_metrics=self.REQUIRED_METRICS, error="Side-effecting processors require allow_side_effects=True"))
                continue
            timings: list[float] = []
            contract_passes = 0
            cfg_fingerprint = None
            try:
                self.oracle.catalog.validate_config(spec, config, f"benchmark:{cid}")
                cfg_fingerprint = _fingerprint({"candidate_id": cid, "method_version": candidate.version, "config": config})
                qualities: list[float] = []
                costs: list[float] = []
                complexities: list[float] = []
                evolutions: list[float] = []
                for case in cases:
                    if set(case.input_ports) != set(spec.inputs):
                        raise ConfigurationError(f"Case '{case.case_id}' ports {sorted(case.input_ports)} do not match {sorted(spec.inputs)}")
                    for port_name, contract in spec.inputs.items():
                        contract.validate(case.input_ports[port_name], stage=f"benchmark:{cid}", port=port_name)
                    for _ in range(self.warmups):
                        ctx = (self.context_factory or self._default_context)(candidate, case, f"warmup-{uuid.uuid4().hex}")
                        output = spec.processor(copy.deepcopy(dict(case.input_ports)), config, ctx)
                        self._validate_output(candidate, spec, output)
                    for _ in range(self.repeats):
                        ctx = (self.context_factory or self._default_context)(candidate, case, f"bench-{uuid.uuid4().hex}")
                        start = time.perf_counter()
                        output = spec.processor(copy.deepcopy(dict(case.input_ports)), config, ctx)
                        elapsed_ms = (time.perf_counter() - start) * 1000.0
                        self._validate_output(candidate, spec, output)
                        timings.append(elapsed_ms)
                        contract_passes += 1
                        if self.quality_evaluator is not None:
                            qualities.append(_score(self.quality_evaluator(candidate, case, output), "quality"))
                        if self.cost_evaluator is not None:
                            cost = self.cost_evaluator(candidate, case, output, elapsed_ms)
                            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(float(cost)) or cost < 0:
                                raise ConfigurationError("cost_evaluator must return a finite non-negative cost per 1k items")
                            costs.append(float(cost))
                        if self.complexity_evaluator is not None:
                            complexities.append(_score(self.complexity_evaluator(candidate, case, output), "complexity"))
                        if self.evolution_evaluator is not None:
                            evolutions.append(_score(self.evolution_evaluator(candidate, case, output), "evolution"))
                metrics = {
                    "quality": statistics.fmean(qualities) if qualities else None,
                    "cost_per_1k": statistics.fmean(costs) if costs else None,
                    "complexity_score": statistics.fmean(complexities) if complexities else None,
                    "evolution_score": statistics.fmean(evolutions) if evolutions else None,
                }
                missing = tuple(k for k, v in metrics.items() if v is None)
                sources = {}
                for metric, callback in (("quality", self.quality_evaluator), ("cost_per_1k", self.cost_evaluator),
                                         ("complexity_score", self.complexity_evaluator), ("evolution_score", self.evolution_evaluator)):
                    if callback is not None:
                        sources[metric] = getattr(callback, "__name__", type(callback).__name__)
                result = CandidateBenchmarkResult(
                    cid, "measured" if not missing else "measured_partial", len(timings),
                    statistics.median(timings), _p95(timings), True,
                    metrics["quality"], metrics["cost_per_1k"], metrics["complexity_score"], metrics["evolution_score"],
                    dataset_fingerprint, cfg_fingerprint, sources, missing)
                results.append(result)
                if not missing:
                    observations.append(BenchmarkObservation(
                        candidate_id=cid, quality=metrics["quality"], latency_ms=statistics.median(timings),
                        cost_per_1k=metrics["cost_per_1k"], complexity_score=metrics["complexity_score"],
                        evolution_score=metrics["evolution_score"], sample_count=len(timings),
                        dataset_fingerprint=dataset_fingerprint, config_fingerprint=cfg_fingerprint,
                        notes="Measured by StageBenchmarkHarness; latency budget uses p95 when available.",
                        latency_p95_ms=_p95(timings), metric_sources=sources,
                        runtime_environment=f"Python {platform.python_version()} / {platform.system()} {platform.machine()}"))
            except Exception as exc:
                results.append(CandidateBenchmarkResult(
                    cid, "failed", sample_count=len(timings),
                    latency_median_ms=statistics.median(timings) if timings else None,
                    latency_p95_ms=_p95(timings) if timings else None,
                    output_contract_passed=bool(timings) and contract_passes == len(timings),
                    dataset_fingerprint=dataset_fingerprint,
                    config_fingerprint=cfg_fingerprint, missing_metrics=self.REQUIRED_METRICS,
                    error_type=type(exc).__name__, error=str(exc)[:1000]))

        ranked_report = self.oracle.evaluate(stage_type, profile, benchmark_observations=observations)
        return BenchmarkRunReport(stage_type, dataset_fingerprint, ranked_report, tuple(results))

    @staticmethod
    def _validate_output(candidate: OracleCandidate, spec, output: Any) -> None:
        if not isinstance(output, dict) or set(output) != set(spec.outputs):
            raise ConfigurationError(f"Candidate {candidate.candidate_id} must return exactly output ports {sorted(spec.outputs)}")
        for port_name, contract in spec.outputs.items():
            contract.validate(output[port_name], stage=f"benchmark:{candidate.candidate_id}", port=port_name)
