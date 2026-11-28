"""Pipeline-level Oracle planning over explicit, versioned Stage port contracts.

Hard constraints are evaluated before enumeration. Only complete, compatible
method assignments are eligible for ranking, and only explicit end-to-end
observations can produce scores. No performance/quality metrics are inferred.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from typing import Any, Iterable, Mapping, Sequence

from .core import ConfigurationError
from .contracts.dynamic import PortContract, compatible
from .oracle import InputProfile, OracleWeights, StageOracle
from .stages.catalog import StageCatalog, standard_catalog


def _port(value: PortContract | Mapping[str, Any], *, where: str) -> PortContract:
    if isinstance(value, PortContract):
        return value
    if not isinstance(value, Mapping) or set(value) - {"kind", "version", "extension"} or "kind" not in value:
        raise ConfigurationError(f"{where} must be a PortContract or object with kind/version/extension")
    return PortContract(value["kind"], value.get("version", "1"), value.get("extension"))


@dataclass(frozen=True)
class PipelineStageSlot:
    """A logical stage position. External inputs are explicit wiring declarations."""
    slot_id: str
    stage_type: str
    profile: InputProfile
    external_inputs: Mapping[str, PortContract] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.slot_id, str) or not self.slot_id.strip():
            raise ConfigurationError("Pipeline slot_id is required")
        if not isinstance(self.stage_type, str) or not self.stage_type.strip():
            raise ConfigurationError(f"Slot '{self.slot_id}' stage_type is required")
        if not isinstance(self.profile, InputProfile):
            raise ConfigurationError(f"Slot '{self.slot_id}' profile must be InputProfile")
        if self.profile.input_ports is not None:
            raise ConfigurationError(
                f"Slot '{self.slot_id}': InputProfile.input_ports cannot declare pipeline wiring; "
                "use external_inputs and PipelineEdge port contracts explicitly")
        if not isinstance(self.external_inputs, Mapping):
            raise ConfigurationError(f"Slot '{self.slot_id}' external_inputs must be a mapping")
        normalized = {}
        for name, contract in self.external_inputs.items():
            if not isinstance(name, str) or not name.strip():
                raise ConfigurationError(f"Slot '{self.slot_id}' external input names must be non-empty strings")
            normalized[name] = _port(contract, where=f"{self.slot_id}.external_inputs.{name}")
        object.__setattr__(self, "external_inputs", normalized)


@dataclass(frozen=True)
class PipelineEdge:
    source_stage: str
    source_port: str
    target_stage: str
    target_port: str

    def __post_init__(self):
        for name in ("source_stage", "source_port", "target_stage", "target_port"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"PipelineEdge.{name} is required")


@dataclass(frozen=True)
class PipelineBlueprint:
    pipeline_id: str
    slots: tuple[PipelineStageSlot, ...]
    edges: tuple[PipelineEdge, ...]

    def __post_init__(self):
        if not isinstance(self.pipeline_id, str) or not self.pipeline_id.strip():
            raise ConfigurationError("pipeline_id is required")
        object.__setattr__(self, "slots", tuple(self.slots))
        object.__setattr__(self, "edges", tuple(self.edges))
        if not self.slots:
            raise ConfigurationError("Pipeline blueprint must contain at least one Stage slot")
        if any(not isinstance(slot, PipelineStageSlot) for slot in self.slots):
            raise ConfigurationError("Pipeline blueprint slots must be PipelineStageSlot instances")
        if any(not isinstance(edge, PipelineEdge) for edge in self.edges):
            raise ConfigurationError("Pipeline blueprint edges must be PipelineEdge instances")
        ids = [slot.slot_id for slot in self.slots]
        if len(ids) != len(set(ids)):
            raise ConfigurationError("Pipeline slot IDs must be unique")


@dataclass(frozen=True)
class PipelineBenchmarkObservation:
    """Measured whole-pipeline metrics with reproducibility metadata."""
    combination_id: str
    quality: float
    latency_ms: float
    cost_per_1k: float
    complexity_score: float
    evolution_score: float
    sample_count: int
    dataset_fingerprint: str
    config_fingerprint: str
    metric_sources: Mapping[str, str]
    latency_p95_ms: float | None = None
    runtime_environment: str = ""

    def __post_init__(self):
        if not isinstance(self.combination_id, str) or not self.combination_id.strip():
            raise ConfigurationError("combination_id is required")
        for key in ("quality", "complexity_score", "evolution_score"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
                raise ConfigurationError(f"{key} must be a finite value in [0, 1]")
        for key in ("latency_ms", "cost_per_1k"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ConfigurationError(f"{key} must be finite and non-negative")
        if self.latency_p95_ms is not None and (isinstance(self.latency_p95_ms, bool) or not isinstance(self.latency_p95_ms, (int, float)) or not isfinite(self.latency_p95_ms) or self.latency_p95_ms < 0):
            raise ConfigurationError("latency_p95_ms must be finite and non-negative")
        if type(self.sample_count) is not int or self.sample_count < 1:
            raise ConfigurationError("sample_count must be a positive integer")
        for key in ("dataset_fingerprint", "config_fingerprint"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"{key} is required")
        if not isinstance(self.metric_sources, Mapping) or set(self.metric_sources) != {"quality", "latency_ms", "cost_per_1k", "complexity_score", "evolution_score"} or any(not isinstance(v, str) or not v.strip() for v in self.metric_sources.values()):
            raise ConfigurationError("metric_sources must identify the provenance of every ranked metric")
        if not isinstance(self.runtime_environment, str) or not self.runtime_environment.strip():
            raise ConfigurationError("runtime_environment is required for reproducible whole-pipeline ranking")


@dataclass(frozen=True)
class PipelineCombination:
    combination_id: str
    methods: Mapping[str, str]


@dataclass(frozen=True)
class CombinationExclusion:
    slot_id: str
    candidate_id: str
    reason: str
    partial_methods: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineCombinationDecision:
    combination: PipelineCombination
    eligible: bool
    reasons: tuple[str, ...] = ()
    benchmark: PipelineBenchmarkObservation | None = None
    score: float | None = None
    score_components: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineOracleReport:
    pipeline_id: str
    compatible_combinations: tuple[PipelineCombinationDecision, ...]
    ranked: tuple[PipelineCombinationDecision, ...]
    exclusions: tuple[CombinationExclusion, ...]
    search_nodes: int
    truncated: bool
    exclusions_truncated: bool
    weights: OracleWeights
    policy_version: str = "1"

    def to_dict(self) -> dict[str, Any]:
        def decision(d: PipelineCombinationDecision) -> dict[str, Any]:
            return {"combination_id": d.combination.combination_id,
                    "methods": dict(d.combination.methods), "eligible": d.eligible,
                    "reasons": list(d.reasons), "score": d.score,
                    "score_components": dict(d.score_components),
                    "benchmark": asdict(d.benchmark) if d.benchmark else None,
                    "ranked": d.score is not None}
        return {"oracle_pipeline_policy_version": self.policy_version,
                "pipeline_id": self.pipeline_id,
                "compatible_count": len(self.compatible_combinations),
                "ranked_count": len(self.ranked),
                "unbenchmarked_count": sum(d.benchmark is None for d in self.compatible_combinations),
                "measured_unranked_count": sum(d.benchmark is not None and d.score is None for d in self.compatible_combinations),
                "excluded_count": len(self.exclusions), "search_nodes": self.search_nodes,
                "truncated": self.truncated, "exclusions_truncated": self.exclusions_truncated,
                "weights": self.weights.normalized(),
                "compatible_combinations": [decision(d) for d in self.compatible_combinations],
                "ranked_combinations": [decision(d) for d in self.ranked],
                "exclusions": [asdict(e) for e in self.exclusions]}


class PipelineCombinationOracle:
    """Enumerate contract-compatible whole-pipeline choices with bounded search.

    ``profiles`` express constraints, not wiring. Wiring is defined only by each
    slot's ``external_inputs`` and the blueprint's explicit edges. Search order,
    IDs, and output reports are deterministic. Unmeasured combinations remain
    unranked rather than receiving synthetic/default scores.
    """
    def __init__(self, catalog: StageCatalog | None = None, *, rules=None,
                 weights: OracleWeights | None = None, max_combinations: int = 5000,
                 max_search_nodes: int = 100000, max_exclusions: int = 2000):
        if type(max_combinations) is not int or max_combinations < 1:
            raise ConfigurationError("max_combinations must be a positive integer")
        if type(max_search_nodes) is not int or max_search_nodes < 1:
            raise ConfigurationError("max_search_nodes must be a positive integer")
        if type(max_exclusions) is not int or max_exclusions < 1:
            raise ConfigurationError("max_exclusions must be a positive integer")
        self.catalog = catalog or standard_catalog()
        self.stage_oracle = StageOracle(self.catalog, rules=rules, weights=weights)
        self.weights = weights or OracleWeights()
        self.max_combinations = max_combinations
        self.max_search_nodes = max_search_nodes
        self.max_exclusions = max_exclusions

    @staticmethod
    def _combination_id(pipeline_id: str, methods: Mapping[str, str], edges: Sequence[PipelineEdge],
                        specs: Mapping[str, Any], slots: Mapping[str, PipelineStageSlot]) -> str:
        # Include profile, external contracts, method versions, and all port
        # contracts so benchmark evidence cannot be reused for a different plan.
        versions = {slot_id: {"method": spec.version,
                    "inputs": {k: {"kind": v.kind, "version": v.version, "extension": v.extension} for k, v in sorted(spec.inputs.items())},
                    "outputs": {k: {"kind": v.kind, "version": v.version, "extension": v.extension} for k, v in sorted(spec.outputs.items())}}
                    for slot_id, spec in sorted(specs.items())}
        profiles = {}
        for slot_id, slot in sorted(slots.items()):
            profile = asdict(slot.profile)
            profile["required_capabilities"] = sorted(slot.profile.required_capabilities)
            profile["available_dependencies"] = sorted(slot.profile.available_dependencies) if slot.profile.available_dependencies is not None else None
            profile["input_ports"] = None
            profiles[slot_id] = {"profile": profile,
                "external_inputs": {name: {"kind": port.kind, "version": port.version, "extension": port.extension}
                                    for name, port in sorted(slot.external_inputs.items())}}
        data = {"pipeline_id": pipeline_id, "methods": dict(sorted(methods.items())),
                "method_contract_versions": versions, "profiles_and_external_inputs": profiles,
                "edges": [asdict(e) for e in sorted(edges, key=lambda x: (x.source_stage, x.source_port, x.target_stage, x.target_port))]}
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return "sha256:" + hashlib.sha256(encoded.encode()).hexdigest()

    def plan(self, blueprint: PipelineBlueprint, *, observations: Iterable[PipelineBenchmarkObservation] = ()) -> PipelineOracleReport:
        slots = {s.slot_id: s for s in blueprint.slots}
        incoming: dict[str, list[PipelineEdge]] = {sid: [] for sid in slots}
        outgoing: dict[str, list[PipelineEdge]] = {sid: [] for sid in slots}
        seen_edges = set()
        seen_targets = set()
        for edge in blueprint.edges:
            if edge.source_stage not in slots or edge.target_stage not in slots:
                raise ConfigurationError(f"Edge references unknown Stage slot: {edge}")
            if edge.source_stage == edge.target_stage:
                raise ConfigurationError("Self-edges are not allowed")
            key = (edge.source_stage, edge.source_port, edge.target_stage, edge.target_port)
            if key in seen_edges:
                raise ConfigurationError(f"Duplicate pipeline edge: {key}")
            target_key = (edge.target_stage, edge.target_port)
            if target_key in seen_targets:
                raise ConfigurationError(f"Input port {edge.target_stage}.{edge.target_port} has multiple upstream edges")
            seen_targets.add(target_key)
            seen_edges.add(key)
            incoming[edge.target_stage].append(edge)
            outgoing[edge.source_stage].append(edge)
        # Deterministic topological ordering and cycle detection.
        indegree = {sid: len(incoming[sid]) for sid in slots}
        ready = sorted(sid for sid, n in indegree.items() if n == 0)
        order = []
        while ready:
            sid = ready.pop(0)
            order.append(sid)
            for edge in sorted(outgoing[sid], key=lambda x: (x.target_stage, x.target_port)):
                indegree[edge.target_stage] -= 1
                if indegree[edge.target_stage] == 0:
                    ready.append(edge.target_stage)
                    ready.sort()
        if len(order) != len(slots):
            raise ConfigurationError("Pipeline blueprint contains a cycle")
        # Check that each edge names at least one declared output/input port, and
        # that each external input name exists on at least one method candidate.
        for edge in blueprint.edges:
            sources = self.catalog.methods(slots[edge.source_stage].stage_type)
            targets = self.catalog.methods(slots[edge.target_stage].stage_type)
            if not any(edge.source_port in m.outputs for m in sources):
                raise ConfigurationError(f"Edge source port {edge.source_stage}.{edge.source_port} is not declared by any candidate")
            if not any(edge.target_port in m.inputs for m in targets):
                raise ConfigurationError(f"Edge target port {edge.target_stage}.{edge.target_port} is not declared by any candidate")
        for slot in blueprint.slots:
            methods = self.catalog.methods(slot.stage_type)
            if not methods:
                raise ConfigurationError(f"No registered methods for Stage type '{slot.stage_type}'")
            valid_input_names = set().union(*(m.inputs.keys() for m in methods))
            unknown = set(slot.external_inputs) - valid_input_names
            if unknown:
                raise ConfigurationError(f"Slot '{slot.slot_id}' declares unknown external input ports {sorted(unknown)}")
            duplicate = set(slot.external_inputs) & {e.target_port for e in incoming[slot.slot_id]}
            if duplicate:
                raise ConfigurationError(f"Slot '{slot.slot_id}' inputs are both external and connected: {sorted(duplicate)}")

        candidates: dict[str, list[Any]] = {}
        exclusions: list[CombinationExclusion] = []
        exclusions_dropped = 0
        def record_exclusion(item: CombinationExclusion) -> None:
            nonlocal exclusions_dropped
            if len(exclusions) < self.max_exclusions:
                exclusions.append(item)
            else:
                exclusions_dropped += 1
        for sid in order:
            slot = slots[sid]
            candidates[sid] = []
            for spec in self.catalog.methods(slot.stage_type):
                # Feed the StageOracle this candidate's own signature so it can
                # evaluate deployment/data rules without confusing profile facts
                # with graph wiring. Actual wiring is checked separately below.
                signature = {name: port.kind for name, port in spec.inputs.items()}
                effective_profile = replace(slot.profile, contract=next(iter(signature.values()), slot.profile.contract), input_ports=signature or None)
                report = self.stage_oracle.evaluate(slot.stage_type, effective_profile)
                decision = next(d for d in report.decisions if d.candidate.candidate_id == f"{spec.stage_type}/{spec.method}")
                cid = f"{spec.stage_type}/{spec.method}"
                if not decision.eligible:
                    record_exclusion(CombinationExclusion(sid, cid, "; ".join(decision.excluded_reasons)))
                    continue
                missing = set(spec.inputs) - set(slot.external_inputs) - {e.target_port for e in incoming[sid]}
                extra = (set(slot.external_inputs) | {e.target_port for e in incoming[sid]}) - set(spec.inputs)
                if missing:
                    record_exclusion(CombinationExclusion(sid, cid, f"Unconnected required input ports: {sorted(missing)}"))
                    continue
                if extra:
                    record_exclusion(CombinationExclusion(sid, cid, f"Wiring references unsupported input ports: {sorted(extra)}"))
                    continue
                mismatch = [f"external input {name}: supplied {supplied.kind}@{supplied.version}, expected {spec.inputs[name].kind}@{spec.inputs[name].version}"
                            for name, supplied in slot.external_inputs.items() if name in spec.inputs and not compatible(supplied, spec.inputs[name])]
                if mismatch:
                    record_exclusion(CombinationExclusion(sid, cid, "; ".join(mismatch)))
                    continue
                candidates[sid].append(spec)
            candidates[sid].sort(key=lambda x: (x.stage_type, x.method))

        # A zero-candidate slot means no full combination can exist; retain the
        # precise per-candidate exclusions for the user.
        complete: list[PipelineCombinationDecision] = []
        assignment: dict[str, Any] = {}
        search_nodes = 0
        truncated = False
        def recurse(index: int):
            nonlocal search_nodes, truncated
            if truncated:
                return
            if index == len(order):
                if len(complete) >= self.max_combinations:
                    truncated = True
                    return
                methods = {sid: f"{spec.stage_type}/{spec.method}" for sid, spec in assignment.items()}
                cid = self._combination_id(blueprint.pipeline_id, methods, blueprint.edges, assignment, slots)
                complete.append(PipelineCombinationDecision(PipelineCombination(cid, dict(methods)), True))
                return
            sid = order[index]
            for spec in candidates[sid]:
                search_nodes += 1
                if search_nodes > self.max_search_nodes:
                    truncated = True
                    return
                assignment[sid] = spec
                compatible_now = True
                for edge in incoming[sid]:
                    if edge.source_stage not in assignment:
                        continue
                    source_spec = assignment[edge.source_stage]
                    source_port = source_spec.outputs.get(edge.source_port)
                    target_port = spec.inputs.get(edge.target_port)
                    if source_port is None or target_port is None:
                        reason = f"edge {edge.source_stage}.{edge.source_port} -> {sid}.{edge.target_port} is not supported by selected methods"
                        compatible_now = False
                    elif not compatible(source_port, target_port):
                        reason = (f"contract mismatch on {edge.source_stage}.{edge.source_port} -> {sid}.{edge.target_port}: "
                                  f"{source_port.kind}@{source_port.version} cannot satisfy {target_port.kind}@{target_port.version}")
                        compatible_now = False
                    else:
                        continue
                    partial = {k: f"{v.stage_type}/{v.method}" for k, v in assignment.items()}
                    record_exclusion(CombinationExclusion(sid, f"{spec.stage_type}/{spec.method}", reason, partial))
                    break
                if compatible_now:
                    recurse(index + 1)
                assignment.pop(sid, None)
                if truncated:
                    return
        recurse(0)
        if len(complete) > self.max_combinations:
            complete = complete[:self.max_combinations]
        # Observations are keyed to the exact complete combination fingerprint.
        observation_map = {}
        for observation in observations:
            if not isinstance(observation, PipelineBenchmarkObservation):
                raise ConfigurationError("Pipeline observations must be PipelineBenchmarkObservation instances")
            if observation.combination_id in observation_map:
                raise ConfigurationError(f"Duplicate observation for combination {observation.combination_id}")
            observation_map[observation.combination_id] = observation
        known = {d.combination.combination_id for d in complete}
        if observation_map:
            dataset_fingerprints = {o.dataset_fingerprint for o in observation_map.values()}
            if len(dataset_fingerprints) != 1:
                raise ConfigurationError("Whole-pipeline observations must use the same dataset fingerprint for comparison")
            metric_sources = {tuple(sorted(o.metric_sources.items())) for o in observation_map.values()}
            if len(metric_sources) != 1:
                raise ConfigurationError("Whole-pipeline observations must use identical metric evaluator provenance for fair comparison")
            environments = {o.runtime_environment for o in observation_map.values()}
            if len(environments) != 1:
                raise ConfigurationError("Whole-pipeline observations must use the same runtime environment for fair comparison")
        unknown = set(observation_map) - known
        if unknown:
            raise ConfigurationError(f"Observations reference unknown/incompatible combinations: {sorted(unknown)}")
        observed = []
        for decision in complete:
            obs = observation_map.get(decision.combination.combination_id)
            if obs is None:
                observed.append(decision)
                continue
            observed.append(replace(decision, benchmark=obs))
        measured = [d for d in observed if d.benchmark is not None]
        ranked = []
        # Min-max normalization is comparative. A single measured combination
        # has no peer baseline, so do not assign it an arbitrary 0.5 score.
        if len(measured) >= 2:
            metric_values = {
                "quality": {d.combination.combination_id: d.benchmark.quality for d in measured},
                "latency": {d.combination.combination_id: d.benchmark.latency_p95_ms if d.benchmark.latency_p95_ms is not None else d.benchmark.latency_ms for d in measured},
                "cost": {d.combination.combination_id: d.benchmark.cost_per_1k for d in measured},
                "complexity": {d.combination.combination_id: d.benchmark.complexity_score for d in measured},
                "evolution": {d.combination.combination_id: d.benchmark.evolution_score for d in measured},
            }
            weights = self.weights.normalized()
            for decision in measured:
                cid = decision.combination.combination_id
                components = {}
                for metric, values in metric_values.items():
                    low, high = min(values.values()), max(values.values())
                    value = values[cid]
                    normalized = 0.5 if high == low else (value - low) / (high - low)
                    components[metric] = normalized if metric in {"quality", "evolution"} else 1.0 - normalized
                score = sum(weights[key] * components[key] for key in weights)
                ranked.append(replace(decision, score=score, score_components=components))
        ranked.sort(key=lambda d: (-(d.score if d.score is not None else -1), d.combination.combination_id))
        return PipelineOracleReport(blueprint.pipeline_id, tuple(observed), tuple(ranked),
                                    tuple(exclusions[:self.max_exclusions]), search_nodes, truncated,
                                    exclusions_dropped > 0, self.weights)

    def rank_with_runner(self, blueprint: PipelineBlueprint, benchmark_runner, *,
                         combination_ids: Iterable[str] | None = None) -> PipelineOracleReport:
        """Run a trusted end-to-end benchmark callback for compatible combinations.

        The callback receives a complete ``PipelineCombination`` and must return
        a ``PipelineBenchmarkObservation`` with the exact combination ID plus
        dataset/config fingerprints and metric provenance. The Oracle does not
        execute arbitrary code from the blueprint or synthesize missing metrics.
        """
        if not callable(benchmark_runner):
            raise ConfigurationError("benchmark_runner must be callable")
        preliminary = self.plan(blueprint)
        selected = set(combination_ids) if combination_ids is not None else None
        known = {d.combination.combination_id for d in preliminary.compatible_combinations}
        if selected is not None and selected - known:
            raise ConfigurationError(f"Unknown/incompatible combination IDs: {sorted(selected - known)}")
        observations = []
        for decision in preliminary.compatible_combinations:
            cid = decision.combination.combination_id
            if selected is not None and cid not in selected:
                continue
            observation = benchmark_runner(decision.combination)
            if not isinstance(observation, PipelineBenchmarkObservation):
                raise ConfigurationError("benchmark_runner must return PipelineBenchmarkObservation")
            if observation.combination_id != cid:
                raise ConfigurationError(f"Benchmark runner returned '{observation.combination_id}' while measuring '{cid}'")
            observations.append(observation)
        return self.plan(blueprint, observations=observations)


# Short public name used by the 2.8.6 design/report; both names reference the
# same implementation, not parallel Oracle implementations.
PipelineOracle = PipelineCombinationOracle
