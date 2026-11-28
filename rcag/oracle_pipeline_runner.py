"""Trusted in-process executor used by Oracle for whole-pipeline benchmarks.

Only processors already present in an explicitly supplied StageCatalog execute.
The blueprint selects registered identifiers; it never imports or evaluates code.
"""
from __future__ import annotations

from typing import Any, Mapping

from .core import ConfigurationError
from .oracle_pipeline import PipelineBlueprint, PipelineCombination
from .runtime.graph_runtime import TrustedExecutionContext
from .stages.catalog import StageCatalog, standard_catalog


class CatalogPipelineRunner:
    """Execute a compatible PipelineCombination through trusted catalog methods.

    External inputs are namespaced as ``"<slot_id>.<port_name>"``. Stage config
    is supplied by slot ID. This executor is intentionally synchronous and
    in-process; use a supervised worker callback for untrusted/remote processors,
    deadlines, cancellation, or hard memory/CPU isolation.
    """
    def __init__(self, blueprint: PipelineBlueprint, *, catalog: StageCatalog | None = None,
                 stage_configs: Mapping[str, Mapping[str, Any]] | None = None,
                 rag: Any = None, agent: Any = None, index_registry: Any = None,
                 owner_id: str | None = None):
        self.blueprint = blueprint
        self.catalog = catalog or standard_catalog()
        self.stage_configs = {str(k): dict(v) for k, v in (stage_configs or {}).items()}
        self.rag, self.agent, self.index_registry, self.owner_id = rag, agent, index_registry, owner_id
        slot_ids = {slot.slot_id for slot in blueprint.slots}
        unknown_config_slots = set(self.stage_configs) - slot_ids
        if unknown_config_slots:
            raise ConfigurationError(f"Stage configs reference unknown slots: {sorted(unknown_config_slots)}")

    def __call__(self, combination: PipelineCombination, input_ports: Mapping[str, Any],
                 case: Any, execution_id: str) -> Mapping[str, Any]:
        if not isinstance(input_ports, Mapping):
            raise ConfigurationError("Pipeline inputs must be a mapping")
        slots = {slot.slot_id: slot for slot in self.blueprint.slots}
        if set(combination.methods) != set(slots):
            raise ConfigurationError("Combination must select exactly one method for every pipeline slot")
        incoming: dict[str, dict[str, tuple[str, str]]] = {sid: {} for sid in slots}
        outgoing_edges: dict[str, set[str]] = {sid: set() for sid in slots}
        indegree = {sid: 0 for sid in slots}
        for edge in self.blueprint.edges:
            incoming[edge.target_stage][edge.target_port] = (edge.source_stage, edge.source_port)
            if edge.target_stage not in outgoing_edges[edge.source_stage]:
                outgoing_edges[edge.source_stage].add(edge.target_stage)
                indegree[edge.target_stage] += 1
        ready = sorted(sid for sid, degree in indegree.items() if degree == 0)
        order: list[str] = []
        while ready:
            sid = ready.pop(0)
            order.append(sid)
            for target in sorted(outgoing_edges[sid]):
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
                    ready.sort()
        if len(order) != len(slots):
            raise ConfigurationError("Cannot execute a cyclic Pipeline blueprint")

        stage_outputs: dict[str, dict[str, Any]] = {}
        for sid in order:
            slot = slots[sid]
            identifier = combination.methods[sid]
            if identifier.count("/") != 1:
                raise ConfigurationError(f"Invalid catalog method identifier for slot '{sid}': {identifier!r}")
            stage_type, method = identifier.split("/", 1)
            if stage_type != slot.stage_type:
                raise ConfigurationError(f"Combination stage type does not match slot '{sid}'")
            spec = self.catalog.get((stage_type, method))
            if spec.processor is None:
                raise ConfigurationError(f"No trusted processor registered for {identifier}")
            config = dict(self.stage_configs.get(sid, {}))
            self.catalog.validate_config(spec, config, sid)
            ports: dict[str, Any] = {}
            for port, contract in spec.inputs.items():
                if port in incoming[sid]:
                    source_sid, source_port = incoming[sid][port]
                    if source_sid not in stage_outputs or source_port not in stage_outputs[source_sid]:
                        raise ConfigurationError(f"Upstream output {source_sid}.{source_port} is unavailable for {sid}.{port}")
                    value = stage_outputs[source_sid][source_port]
                else:
                    key = f"{sid}.{port}"
                    if key not in input_ports:
                        raise ConfigurationError(f"Missing external pipeline input '{key}'")
                    value = input_ports[key]
                contract.validate(value, stage=sid, port=port)
                ports[port] = value
            context = TrustedExecutionContext(stage_id=sid, execution_id=execution_id,
                inputs=dict(input_ports), rag=self.rag, agent=self.agent,
                index_registry=self.index_registry, owner_id=self.owner_id)
            result = spec.processor(ports, config, context)
            if not isinstance(result, dict) or set(result) != set(spec.outputs):
                raise ConfigurationError(f"Stage '{sid}' must return exactly its declared output ports {sorted(spec.outputs)}")
            for port, contract in spec.outputs.items():
                contract.validate(result[port], stage=sid, port=port)
            stage_outputs[sid] = result

        targets = {edge.source_stage for edge in self.blueprint.edges}
        sinks = sorted(set(slots) - targets)
        return {f"{sid}.{port}": value for sid in sinks for port, value in stage_outputs[sid].items()}
