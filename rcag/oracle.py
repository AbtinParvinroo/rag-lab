"""Contract-first Oracle for pruning and evidence-based ranking of Stage methods.

The Oracle deliberately separates deterministic exclusion from empirical ranking.
It never invents quality, latency, cost, complexity, or evolution measurements.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib.util import find_spec
from math import isfinite
from typing import Any, Callable, Iterable, Mapping

from .core import ConfigurationError
from .stages.catalog import StageCatalog, StageMethod, standard_catalog


@dataclass(frozen=True)
class InputProfile:
    """Facts about the input and deployment constraints for one stage decision."""
    contract: str
    data_kind: str | None = None
    item_count: int | None = None
    avg_text_chars: int | None = None
    estimated_tokens: int | None = None
    structured: bool | None = None
    multimodal: bool | None = None
    sensitive: bool | None = None
    requires_local: bool = False
    latency_budget_ms: float | None = None
    cost_budget_per_1k: float | None = None
    required_capabilities: frozenset[str] = frozenset()
    available_dependencies: frozenset[str] | None = None
    input_ports: Mapping[str, str] | None = None

    def __post_init__(self):
        if not isinstance(self.contract, str) or not self.contract.strip():
            raise ConfigurationError("InputProfile.contract must be a non-empty string")
        if self.input_ports is not None:
            if not isinstance(self.input_ports, Mapping) or not self.input_ports:
                raise ConfigurationError("input_ports must be a non-empty port-to-contract mapping when provided")
            if any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip() for k, v in self.input_ports.items()):
                raise ConfigurationError("input_ports must contain non-empty string port names and contracts")
            object.__setattr__(self, "input_ports", dict(self.input_ports))
        for name in ("required_capabilities", "available_dependencies"):
            value = getattr(self, name)
            if value is None and name == "available_dependencies":
                continue
            if isinstance(value, str) or not isinstance(value, (set, frozenset, list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in value):
                raise ConfigurationError(f"{name} must be a collection of non-empty strings")
            object.__setattr__(self, name, frozenset(value))
        for name in ("structured", "multimodal", "sensitive", "requires_local"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ConfigurationError(f"{name} must be boolean or None")
        for name in ("item_count", "avg_text_chars", "estimated_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ConfigurationError(f"{name} must be a non-negative integer or None")
        for name in ("latency_budget_ms", "cost_budget_per_1k"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, float)) or not isfinite(value) or value < 0):
                raise ConfigurationError(f"{name} must be a finite non-negative number or None")


@dataclass(frozen=True)
class ConstraintRule:
    """A reviewed, deterministic exclusion rule; no executable expressions are accepted.

    Operators: eq, ne, in, not_in, gt, gte, lt, lte, truthy, falsy.
    """
    rule_id: str
    reason: str
    field: str
    operator: str
    value: Any
    stage_type: str | None = None
    method: str | None = None

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() for value in (self.rule_id, self.reason, self.field)):
            raise ConfigurationError("Constraint rule id, reason, and field are required")
        if self.operator not in {"eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte", "truthy", "falsy"}:
            raise ConfigurationError(f"Unsupported constraint operator: {self.operator}")
        if self.operator in {"in", "not_in"} and (isinstance(self.value, Mapping) or not isinstance(self.value, (str, list, tuple, set, frozenset))):
            raise ConfigurationError(f"Constraint operator '{self.operator}' requires a sequence or string value")
        if self.operator in {"gt", "gte", "lt", "lte"} and (isinstance(self.value, bool) or not isinstance(self.value, (int, float)) or not isfinite(float(self.value))):
            raise ConfigurationError(f"Constraint operator '{self.operator}' requires a finite numeric value")

    def matches(self, stage_type: str, method: str, profile: InputProfile) -> bool:
        if self.stage_type is not None and self.stage_type != stage_type:
            return False
        if self.method is not None and self.method != method:
            return False
        if not hasattr(profile, self.field):
            raise ConfigurationError(f"Constraint '{self.rule_id}' references unknown profile field '{self.field}'")
        actual = getattr(profile, self.field)
        op, expected = self.operator, self.value
        if actual is None:
            return False
        if op in {"gt", "gte", "lt", "lte"} and (isinstance(actual, bool) or not isinstance(actual, (int, float))):
            raise ConfigurationError(f"Constraint '{self.rule_id}' uses numeric operator on non-numeric profile field '{self.field}'")
        if op == "eq": return actual == expected
        if op == "ne": return actual != expected
        if op == "in": return actual in expected
        if op == "not_in": return actual not in expected
        if op == "gt": return actual > expected
        if op == "gte": return actual >= expected
        if op == "lt": return actual < expected
        if op == "lte": return actual <= expected
        if op == "truthy": return bool(actual)
        return not bool(actual)


@dataclass(frozen=True)
class OracleCandidate:
    stage_type: str
    method: str
    input_contracts: Mapping[str, str]
    output_contracts: Mapping[str, str]
    capabilities: frozenset[str]
    optional_dependency: str | None
    version: str
    built_in: bool = True
    complexity_class: str = "unknown"
    cost_model: str = "unknown"
    data_kinds: frozenset[str] = frozenset()
    quality_metrics: frozenset[str] = frozenset()

    @property
    def candidate_id(self) -> str:
        return f"{self.stage_type}/{self.method}"


@dataclass(frozen=True)
class BenchmarkObservation:
    """Metrics from a real benchmark run; values are never inferred by Oracle."""
    candidate_id: str
    quality: float
    latency_ms: float
    cost_per_1k: float
    complexity_score: float
    evolution_score: float
    sample_count: int
    dataset_fingerprint: str
    config_fingerprint: str
    notes: str = ""
    latency_p95_ms: float | None = None
    metric_sources: Mapping[str, str] = field(default_factory=dict)
    runtime_environment: str = ""

    def __post_init__(self):
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ConfigurationError("candidate_id is required")
        for name in ("quality", "complexity_score", "evolution_score"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
                raise ConfigurationError(f"{name} must be between 0 and 1")
        for name in ("latency_ms", "cost_per_1k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ConfigurationError(f"{name} must be finite and non-negative")
        if self.latency_p95_ms is not None and (not isinstance(self.latency_p95_ms, (int, float)) or not isfinite(self.latency_p95_ms) or self.latency_p95_ms < 0):
            raise ConfigurationError("latency_p95_ms must be finite and non-negative when provided")
        if not isinstance(self.metric_sources, Mapping) or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in self.metric_sources.items()):
            raise ConfigurationError("metric_sources must map metric names to non-empty provenance strings")
        if not isinstance(self.runtime_environment, str):
            raise ConfigurationError("runtime_environment must be a string")
        if type(self.sample_count) is not int or self.sample_count < 1:
            raise ConfigurationError("sample_count must be a positive integer")
        if not isinstance(self.dataset_fingerprint, str) or not self.dataset_fingerprint.strip() or not isinstance(self.config_fingerprint, str) or not self.config_fingerprint.strip():
            raise ConfigurationError("Dataset and config fingerprints are required for reproducibility")
        if not isinstance(self.notes, str):
            raise ConfigurationError("notes must be a string")


@dataclass(frozen=True)
class OracleWeights:
    quality: float = 0.45
    latency: float = 0.15
    cost: float = 0.15
    complexity: float = 0.10
    evolution: float = 0.15

    def __post_init__(self):
        vals = (self.quality, self.latency, self.cost, self.complexity, self.evolution)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v < 0 for v in vals) or sum(vals) <= 0:
            raise ConfigurationError("Oracle weights must be finite, non-negative, and have a positive sum")

    def normalized(self) -> dict[str, float]:
        total = self.quality + self.latency + self.cost + self.complexity + self.evolution
        return {k: v / total for k, v in asdict(self).items()}


@dataclass(frozen=True)
class CandidateDecision:
    candidate: OracleCandidate
    eligible: bool
    excluded_reasons: tuple[str, ...] = ()
    score: float | None = None
    score_components: Mapping[str, float] = field(default_factory=dict)
    benchmarked: bool = False
    benchmark: BenchmarkObservation | None = None


@dataclass(frozen=True)
class OracleReport:
    stage_type: str
    input_profile: InputProfile
    decisions: tuple[CandidateDecision, ...]
    weights: OracleWeights
    policy_version: str = "1"

    @property
    def eligible(self) -> tuple[CandidateDecision, ...]:
        return tuple(x for x in self.decisions if x.eligible)

    @property
    def ranked(self) -> tuple[CandidateDecision, ...]:
        return tuple(sorted((x for x in self.decisions if x.eligible and x.benchmarked),
                            key=lambda x: (-(x.score if x.score is not None else -1), x.candidate.candidate_id)))

    @property
    def unbenchmarked(self) -> tuple[CandidateDecision, ...]:
        return tuple(x for x in self.decisions if x.eligible and not x.benchmarked)

    def to_dict(self) -> dict[str, Any]:
        def decision_dict(d: CandidateDecision) -> dict[str, Any]:
            return {
                "candidate_id": d.candidate.candidate_id,
                "stage_type": d.candidate.stage_type,
                "method": d.candidate.method,
                "built_in": d.candidate.built_in,
                "eligible": d.eligible,
                "excluded_reasons": list(d.excluded_reasons),
                "score": d.score,
                "score_components": dict(d.score_components),
                "benchmarked": d.benchmarked,
                "benchmark": asdict(d.benchmark) if d.benchmark else None,
                "capabilities": sorted(d.candidate.capabilities),
                "complexity_class": d.candidate.complexity_class,
                "cost_model": d.candidate.cost_model,
                "data_kinds": sorted(d.candidate.data_kinds),
                "quality_metrics": sorted(d.candidate.quality_metrics),
                "input_contracts": dict(d.candidate.input_contracts),
                "output_contracts": dict(d.candidate.output_contracts),
            }
        return {
            "oracle_policy_version": self.policy_version,
            "stage_type": self.stage_type,
            "input_profile": {**asdict(self.input_profile),
                              "required_capabilities": sorted(self.input_profile.required_capabilities),
                              "available_dependencies": sorted(self.input_profile.available_dependencies) if self.input_profile.available_dependencies is not None else None},
            "weights": self.weights.normalized(),
            "eligible_count": len(self.eligible),
            "excluded_count": sum(not x.eligible for x in self.decisions),
            "ranked_count": len(self.ranked),
            "decisions": [decision_dict(d) for d in self.decisions],
            "ranked_candidate_ids": [d.candidate.candidate_id for d in self.ranked],
            "unbenchmarked_candidate_ids": [d.candidate.candidate_id for d in self.unbenchmarked],
        }


class StageOracle:
    """Two-pass Stage selector: deterministic pruning, then measured ranking."""
    def __init__(self, catalog: StageCatalog | None = None, *, rules: Iterable[ConstraintRule] | None = None, weights: OracleWeights | None = None):
        self.catalog = catalog or standard_catalog()
        if rules is None:
            from pathlib import Path
            self.rules = load_constraint_rules(str(Path(__file__).with_name("oracle_constraints.json")))
        else:
            self.rules = tuple(rules)
        self.weights = weights or OracleWeights()

    def candidates(self, stage_type: str) -> tuple[OracleCandidate, ...]:
        found = []
        for spec in self.catalog.methods(stage_type):
            found.append(OracleCandidate(spec.stage_type, spec.method,
                {k: v.kind for k, v in spec.inputs.items()},
                {k: v.kind for k, v in spec.outputs.items()},
                spec.capabilities, spec.optional_dependency, spec.version, spec.built_in,
                spec.complexity_class, spec.cost_model, spec.data_kinds, spec.quality_metrics))
        return tuple(found)

    @staticmethod
    def _contract_compatible(expected: str, actual: str) -> bool:
        # Exact match is the safe default. Explicit union contracts can list alternatives with '|'.
        return actual == expected or expected == "Any" or actual == "Any" or actual in expected.split("|")

    def evaluate(self, stage_type: str, profile: InputProfile, *, benchmark_observations: Iterable[BenchmarkObservation] = ()) -> OracleReport:
        candidates = self.candidates(stage_type)
        observations: dict[str, BenchmarkObservation] = {}
        for obs in benchmark_observations:
            if obs.candidate_id in observations:
                raise ConfigurationError(f"Duplicate benchmark observation for {obs.candidate_id}")
            observations[obs.candidate_id] = obs
        known = {c.candidate_id for c in candidates}
        unknown = set(observations) - known
        if unknown:
            raise ConfigurationError(f"Benchmark observations reference unknown candidates: {sorted(unknown)}")
        decisions = []
        for candidate in candidates:
            reasons: list[str] = []
            spec = self.catalog.get((candidate.stage_type, candidate.method))
            expected_ports = {name: port.kind for name, port in spec.inputs.items()}
            if profile.input_ports is not None:
                if set(profile.input_ports) != set(expected_ports):
                    reasons.append(f"Input ports {sorted(profile.input_ports)} do not match required ports {sorted(expected_ports)}")
                else:
                    mismatches = [f"{name}: expected {expected_ports[name]}, received {profile.input_ports[name]}"
                                  for name in expected_ports
                                  if expected_ports[name] != "Any" and profile.input_ports[name] != expected_ports[name]]
                    if mismatches:
                        reasons.append("Input contract mismatch: " + "; ".join(mismatches))
            elif len(expected_ports) > 1:
                reasons.append(f"Candidate requires {len(expected_ports)} named input ports; provide input_ports to evaluate its complete signature")
            elif len(expected_ports) == 1:
                expected_contract = next(iter(expected_ports.values()))
                if profile.contract != expected_contract and expected_contract != "Any":
                    reasons.append(f"Input contract '{profile.contract}' does not match declared input port contract '{expected_contract}'")
            if profile.required_capabilities and not profile.required_capabilities <= candidate.capabilities:
                # Do not infer capabilities from method names. Missing declarations are not proof of support.
                reasons.append("Required capabilities are not explicitly declared for this StageMethod")
            if profile.requires_local and "remote_endpoint" in candidate.capabilities:
                reasons.append("Profile requires local execution but candidate declares remote_endpoint")
            dep = candidate.optional_dependency
            available = profile.available_dependencies
            if dep and available is not None and dep not in available:
                reasons.append(f"Required optional dependency '{dep}' is not in the supplied available-dependency set")
            elif dep and available is None and find_spec(dep) is None:
                reasons.append(f"Required optional dependency '{dep}' is not installed")
            for rule in self.rules:
                if rule.matches(candidate.stage_type, candidate.method, profile):
                    reasons.append(f"[{rule.rule_id}] {rule.reason}")
            reasons = list(dict.fromkeys(reasons))
            obs = observations.get(candidate.candidate_id)
            measured_latency = (obs.latency_p95_ms if obs is not None and obs.latency_p95_ms is not None else obs.latency_ms if obs is not None else None)
            if obs is not None and profile.latency_budget_ms is not None and measured_latency > profile.latency_budget_ms:
                reasons.append(f"Measured p95 latency {measured_latency:g} ms exceeds budget {profile.latency_budget_ms:g} ms")
            if obs is not None and profile.cost_budget_per_1k is not None and obs.cost_per_1k > profile.cost_budget_per_1k:
                reasons.append(f"Measured cost {obs.cost_per_1k:g} per 1k exceeds budget {profile.cost_budget_per_1k:g}")
            reasons = list(dict.fromkeys(reasons))
            eligible = not reasons
            # Preserve measured observations even when the measured budget itself excludes a candidate.
            # Eligibility controls ranking; it must not erase diagnostic evidence.
            decisions.append(CandidateDecision(candidate, eligible, tuple(reasons), benchmark=obs,
                                               benchmarked=bool(obs)))
        eligible_benchmarked = [d for d in decisions if d.eligible and d.benchmarked and d.benchmark]
        if eligible_benchmarked:
            metrics = {
                "quality": {d.candidate.candidate_id: d.benchmark.quality for d in eligible_benchmarked},
                "latency": {d.candidate.candidate_id: d.benchmark.latency_ms for d in eligible_benchmarked},
                "cost": {d.candidate.candidate_id: d.benchmark.cost_per_1k for d in eligible_benchmarked},
                "complexity": {d.candidate.candidate_id: d.benchmark.complexity_score for d in eligible_benchmarked},
                "evolution": {d.candidate.candidate_id: d.benchmark.evolution_score for d in eligible_benchmarked},
            }
            weights = self.weights.normalized()
            utilities: dict[str, dict[str, float]] = {d.candidate.candidate_id: {} for d in eligible_benchmarked}
            for metric, values in metrics.items():
                low, high = min(values.values()), max(values.values())
                for cid, value in values.items():
                    # A tied metric carries no discriminating evidence; neutral utility avoids
                    # awarding every candidate a perfect score when only one was measured.
                    normalized = 0.5 if high == low else (value - low) / (high - low)
                    utilities[cid][metric] = normalized if metric == "quality" or metric == "evolution" else 1.0 - normalized
            scored = {}
            for cid, parts in utilities.items():
                score = sum(weights[k] * parts[k] for k in weights)
                scored[cid] = (score, parts)
            decisions = [CandidateDecision(d.candidate, d.eligible, d.excluded_reasons,
                          scored[d.candidate.candidate_id][0], scored[d.candidate.candidate_id][1], True, d.benchmark)
                         if d.eligible and d.benchmarked else d for d in decisions]
        return OracleReport(stage_type, profile, tuple(decisions), self.weights)

    def rank_with_runner(self, stage_type: str, profile: InputProfile,
                         benchmark_runner: Callable[[OracleCandidate], BenchmarkObservation], *,
                         candidate_ids: Iterable[str] | None = None) -> OracleReport:
        """Run caller-supplied real benchmarks only for hard-constraint survivors.

        The runner owns dataset/model setup and must return measured metrics with fingerprints.
        Failures propagate; Oracle never fabricates a score for failed or missing measurements.
        """
        preliminary = self.evaluate(stage_type, profile)
        selected = set(candidate_ids) if candidate_ids is not None else None
        observations = []
        for decision in preliminary.eligible:
            cid = decision.candidate.candidate_id
            if selected is not None and cid not in selected:
                continue
            obs = benchmark_runner(decision.candidate)
            if obs.candidate_id != cid:
                raise ConfigurationError(f"Benchmark runner returned '{obs.candidate_id}' while measuring '{cid}'")
            observations.append(obs)
        return self.evaluate(stage_type, profile, benchmark_observations=observations)


def load_constraint_rules(path: str) -> tuple[ConstraintRule, ...]:
    """Load declarative JSON rules; executable Python expressions are not supported."""
    import json
    from pathlib import Path
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ConfigurationError("Constraint file must contain a JSON array")
    allowed = {"rule_id", "reason", "field", "operator", "value", "stage_type", "method"}
    rules = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) - allowed or not {"rule_id", "reason", "field", "operator", "value"} <= set(item):
            raise ConfigurationError(f"Invalid constraint rule at index {index}")
        rules.append(ConstraintRule(**item))
    return tuple(rules)
