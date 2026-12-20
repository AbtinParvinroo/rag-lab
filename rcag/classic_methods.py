"""Classic sequential Stage API sharing the trusted Catalog and typed runtime.

The legacy :class:`RAGPipeline` remains unchanged. ``ClassicMethodPipeline`` adds a
classic, ordered-list authoring interface for every Stage/Method in the Catalog.
It infers linear connections by matching exact versioned IO contracts and inserts
typed input sources for ports that must be supplied by the caller. Complex graphs
with branches or deliberate fan-out should use the explicit DAG API instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence
import re

from .core import ConfigurationError
from .contracts.dynamic import compatible
from .stage_catalog import StageCatalog, standard_catalog
from .compiler.dag_v2 import GraphCompiledDefinition, compile_graph_definition
from .runtime.graph_runtime import GraphRuntime, GraphExecution


_SOURCE_BY_KIND = {
    "Text": ("external", "value"),
    "JsonObject": ("json", "value"),
    "QueryInput": ("query", "query"),
    "IndexHandle": ("index-handle", "handle"),
    "Evidence": ("typed-evidence", "value"),
    "Context": ("typed-context", "value"),
    "AgentResult": ("typed-agent-result", "value"),
    "DocumentBatch": ("typed-document-batch", "value"),
    "ChunkBatch": ("typed-chunk-batch", "value"),
    "VectorBatch": ("typed-vector-batch", "value"),
    "RetrievalBatch": ("typed-retrieval-batch", "value"),
    "GenerationInput": ("typed-generation-input", "value"),
    "GenerationOutput": ("typed-generation-output", "value"),
    "ImageBatch": ("typed-image-batch", "value"),
    "BlobBatch": ("typed-blob-batch", "value"),
    "TableBatch": ("typed-table-batch", "value"),
}


@dataclass(frozen=True)
class ClassicPlan:
    """Inspectable, normalized plan created from an ordered Stage list."""
    compiled: GraphCompiledDefinition
    external_sources: tuple[dict[str, str], ...]


class ClassicMethodPipeline:
    """Run any registered Stage/Method through a classic ordered pipeline.

    ``stages`` is an ordered list of ``{id, type, method, config?}`` mappings.
    For each input port, the builder uses an explicitly supplied binding first,
    otherwise the latest earlier output with an exactly compatible contract. If
    no compatible earlier output exists, it inserts a typed external input source.

    A binding can be:
      * ``"source_stage.port"`` to connect an earlier stage output;
      * ``"external_name"`` to read a named runtime input;
      * ``{"from": "source_stage.port"}`` or ``{"input": "external_name"}``
        to disambiguate a source reference from an external key.

    By default, outputs from the last user-authored Stage are returned. This is a
    sequential classic interface, not a replacement for explicit DAG branches.
    """
    def __init__(
        self,
        stages: Sequence[Mapping[str, Any]],
        *,
        bindings: Mapping[str, Any] | None = None,
        outputs: Mapping[str, str] | Sequence[str] | None = None,
        name: str = "classic_methods",
        transport: Mapping[str, Any] | None = None,
        stage_catalog: StageCatalog | None = None,
    ):
        if not isinstance(stages, (list, tuple)) or not stages:
            raise ConfigurationError("ClassicMethodPipeline requires a non-empty ordered stages list")
        self.catalog = stage_catalog or standard_catalog()
        self.bindings = dict(bindings or {})
        self.requested_outputs = outputs
        self.name = name
        self.transport = dict(transport or {})
        self.plan = ClassicPlan(self._compile(list(stages)), tuple(self._external_sources))
        self.compiled = self.plan.compiled

    def _compile(self, user_stages: list[Mapping[str, Any]]) -> GraphCompiledDefinition:
        if not isinstance(self.name, str) or not self.name:
            raise ConfigurationError("Classic pipeline name must be non-empty")
        if set(self.transport) - {"mode", "inline_threshold_bytes", "max_payload_bytes", "endpoint"}:
            raise ConfigurationError("Unknown classic transport option")
        pipeline_config = {"max_workers": 1, "fail_fast": True}
        if self.transport:
            pipeline_config["transport"] = self.transport
        normalized_stages: list[dict[str, Any]] = []
        connections: list[dict[str, str]] = []
        known_outputs: list[tuple[str, str, Any]] = []
        ids: set[str] = set()
        self._external_sources: list[dict[str, str]] = []
        normalized_user_ids: list[str] = []
        known_target_refs: set[str] = set()

        def add_source(stage_id: str, contract_kind: str, key: str, target: str) -> tuple[str, str, Any]:
            try:
                method, output_port = _SOURCE_BY_KIND[contract_kind]
            except KeyError as exc:
                raise ConfigurationError(
                    f"No typed external input adapter is registered for contract {contract_kind!r}"
                ) from exc
            source_id = stage_id
            suffix = 2
            while source_id in ids:
                source_id = f"{stage_id}_{suffix}"
                suffix += 1
            ids.add(source_id)
            spec = self.catalog.get(("input", method))
            cfg = {"key": key}
            # Existing query input optionally accepts top_k, but defaults are fine.
            normalized_stages.append({
                "id": source_id, "type": "input", "method": method,
                "contract_version": spec.version, "config": cfg, "retry": {"max_attempts": 1, "backoff_seconds": 0},
            })
            output_contract = spec.outputs[output_port]
            known_outputs.append((source_id, output_port, output_contract))
            self._external_sources.append({
                "stage_id": source_id, "target": target, "key": key,
                "contract": contract_kind, "method": method,
            })
            return source_id, output_port, output_contract

        for index, raw in enumerate(user_stages):
            if not isinstance(raw, Mapping):
                raise ConfigurationError(f"Classic stage at index {index} must be a mapping")
            stage = dict(raw)
            allowed = {"id", "type", "method", "config", "endpoint"}
            unknown = set(stage) - allowed
            if unknown:
                raise ConfigurationError(f"Classic stage {index} has unknown fields {sorted(unknown)}")
            sid, stage_type, method = stage.get("id"), stage.get("type"), stage.get("method")
            if not isinstance(sid, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", sid) is None:
                raise ConfigurationError(f"Invalid classic stage id {sid!r}")
            if sid in ids:
                raise ConfigurationError(f"Duplicate classic stage id {sid!r}")
            ids.add(sid)
            spec = self.catalog.get((stage_type, method))
            config = stage.get("config", {})
            self.catalog.validate_config(spec, config, sid)
            normalized_stage = {
                "id": sid, "type": stage_type, "method": method,
                "contract_version": spec.version, "config": dict(config),
                "retry": {"max_attempts": 1, "backoff_seconds": 0},
            }
            if "endpoint" in stage:
                normalized_stage["endpoint"] = stage["endpoint"]
            normalized_stages.append(normalized_stage)
            normalized_user_ids.append(sid)

            used_refs: set[tuple[str, str]] = set()
            for port, target_contract in spec.inputs.items():
                target_ref = f"{sid}.{port}"
                known_target_refs.add(target_ref)
                binding = self.bindings.get(target_ref)
                if binding is not None:
                    source_ref = None
                    external_key = None
                    if isinstance(binding, str):
                        if "." in binding and any(f"{stage_id}.{out_port}" == binding for stage_id, out_port, _ in known_outputs):
                            source_ref = binding
                        else:
                            external_key = binding
                    elif isinstance(binding, Mapping) and set(binding) == {"from"} and isinstance(binding["from"], str):
                        source_ref = binding["from"]
                    elif isinstance(binding, Mapping) and set(binding) == {"input"} and isinstance(binding["input"], str):
                        external_key = binding["input"]
                    else:
                        raise ConfigurationError(
                            f"Binding for {target_ref} must be an output reference, external key, "
                            "{'from': ref}, or {'input': key}"
                        )
                    if source_ref is not None:
                        ref_parts = source_ref.split(".")
                        if len(ref_parts) != 2:
                            raise ConfigurationError(f"Invalid binding reference {source_ref!r}")
                        matches = [(a, b, c) for a, b, c in known_outputs if (a, b) == tuple(ref_parts)]
                        if not matches:
                            raise ConfigurationError(f"Binding {target_ref} references unavailable prior output {source_ref!r}")
                        source_stage, source_port, source_contract = matches[-1]
                        if not compatible(source_contract, target_contract):
                            raise ConfigurationError(
                                f"Binding {source_ref} -> {target_ref} has incompatible contracts "
                                f"{source_contract.kind} -> {target_contract.kind}"
                            )
                        connections.append({"from": source_ref, "to": target_ref})
                        used_refs.add((source_stage, source_port))
                    else:
                        src = add_source(
                            f"src_{sid}_{port}", target_contract.kind,
                            external_key, target_ref
                        )
                        connections.append({"from": f"{src[0]}.{src[1]}", "to": target_ref})
                    continue

                candidates = [
                    (stage_id, out_port, contract)
                    for stage_id, out_port, contract in reversed(known_outputs)
                    if compatible(contract, target_contract) and (stage_id, out_port) not in used_refs
                ]
                if candidates:
                    source_stage, source_port, source_contract = candidates[0]
                    connections.append({"from": f"{source_stage}.{source_port}", "to": target_ref})
                    used_refs.add((source_stage, source_port))
                else:
                    key = f"{sid}.{port}"
                    src = add_source(f"src_{sid}_{port}", target_contract.kind, key, target_ref)
                    connections.append({"from": f"{src[0]}.{src[1]}", "to": target_ref})

            for port, contract in spec.outputs.items():
                known_outputs.append((sid, port, contract))

        unknown_bindings = set(self.bindings) - known_target_refs
        if unknown_bindings:
            raise ConfigurationError(f"Bindings reference unknown input ports: {sorted(unknown_bindings)}")

        if isinstance(self.requested_outputs, Mapping):
            requested = [{"name": name, "from": ref} for name, ref in self.requested_outputs.items()]
        elif self.requested_outputs is not None:
            requested = []
            for ref in self.requested_outputs:
                if not isinstance(ref, str) or ref.count(".") != 1:
                    raise ConfigurationError(f"Invalid requested output reference {ref!r}")
                requested.append({"name": ref.replace(".", "_"), "from": ref})
        else:
            last = next((s for s in reversed(normalized_stages) if s["id"] in normalized_user_ids), None)
            if last is None:
                raise ConfigurationError("Classic pipeline has no user-authored stages")
            last_spec = self.catalog.get((last["type"], last["method"]))
            requested = [{"name": f"{last['id']}_{port}", "from": f"{last['id']}.{port}"}
                         for port in last_spec.outputs]

        definition = {
            "schema_version": 2,
            "pipeline": {"id": self.name, "config": pipeline_config},
            "stages": normalized_stages,
            "connections": connections,
            "outputs": requested,
        }
        return compile_graph_definition(definition, stage_catalog=self.catalog)

    def run(
        self, inputs: Mapping[str, Any] | None = None, *,
        rag=None, agent=None, cancel_event=None, index_registry=None,
        user_id: str | None = None, logger=None, transport=None,
        transfer_root=None,
    ) -> GraphExecution:
        if inputs is not None and not isinstance(inputs, Mapping):
            raise ConfigurationError("Classic runtime inputs must be a mapping")
        runtime_inputs = dict(inputs or {})
        if any(not isinstance(key, str) for key in runtime_inputs):
            raise ConfigurationError("Classic runtime input keys must be strings")
        # Friendly aliases are accepted only if an alias points to exactly one
        # generated external source. Ambiguous aliases require fully qualified keys.
        aliases_by_source: list[tuple[dict[str, str], list[str]]] = []
        alias_counts: dict[str, int] = {}
        for source in self.plan.external_sources:
            aliases = [source["target"].split(".", 1)[1], source["contract"]]
            if source["contract"] == "Text":
                aliases.extend(["text", "value"])
            elif source["contract"] == "QueryInput":
                aliases.append("query")
            elif source["contract"] == "DocumentBatch":
                aliases.append("documents")
            elif source["contract"] == "ChunkBatch":
                aliases.append("chunks")
            elif source["contract"] == "VectorBatch":
                aliases.append("vectors")
            elif source["contract"] == "Evidence":
                aliases.append("evidence")
            elif source["contract"] == "Context":
                aliases.append("context")
            elif source["contract"] == "JsonObject":
                aliases.extend(["json", "value"])
            aliases = list(dict.fromkeys(aliases))
            aliases_by_source.append((source, aliases))
            for alias in aliases:
                alias_counts[alias] = alias_counts.get(alias, 0) + 1
        for source, aliases in aliases_by_source:
            key = source["key"]
            if key in runtime_inputs:
                continue
            matches = [alias for alias in aliases
                       if alias_counts.get(alias) == 1 and alias in runtime_inputs]
            if len(matches) == 1:
                runtime_inputs[key] = runtime_inputs[matches[0]]
        runtime = GraphRuntime(
            self.compiled, rag=rag, agent=agent, stage_catalog=self.catalog,
            logger=logger, user_id=user_id, index_registry=index_registry,
            transport=transport, transfer_root=transfer_root,
        )
        return runtime.run(runtime_inputs, cancel_event=cancel_event)

    def describe(self) -> dict[str, Any]:
        """Return a JSON-safe view of the normalized classic plan."""
        return {
            "name": self.compiled.name,
            "schema_version": self.compiled.schema_version,
            "fingerprint": self.compiled.fingerprint,
            "stages": list(self.compiled.normalized["stages"]),
            "connections": list(self.compiled.normalized["connections"]),
            "outputs": list(self.compiled.normalized["outputs"]),
            "external_sources": list(self.plan.external_sources),
        }
