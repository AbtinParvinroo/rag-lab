"""Contract-aware DAG execution using the shared scheduler and transfer layer."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..core import ConfigurationError, ComponentError
from ..graph import GraphStage, StageGraph
from ..compiler.dag_v2 import GraphCompiledDefinition
from ..stage_catalog import standard_catalog
from ..observability import ExecutionLogger
from ..contracts.dynamic import PortContract
from ..transport import TransferManager, TransferEnvelope, RemoteStageClient


@dataclass
class GraphExecution:
    status: str
    outputs: dict[str, Any]
    diagnostics: dict[str, Any]
    # Original exceptions are retained for trusted in-process callers only.
    causes: dict[str, BaseException] = field(default_factory=dict)


@dataclass(frozen=True)
class TrustedExecutionContext:
    stage_id: str
    execution_id: str
    inputs: dict[str, Any]
    rag: Any = None
    agent: Any = None
    cancel_event: Any = None
    index_registry: Any = None
    owner_id: str | None = None


class GraphRuntime:
    """Run only trusted catalog processors and move payloads through contracts.

    The default ``in_process`` mode preserves legacy object-sharing behavior.
    ``json`` enforces a serialization boundary; ``artifact`` stores serialized
    outputs as checksummed temporary files; ``auto`` uses inline JSON for small
    payloads and artifact files for large payloads. Artifacts are local to one
    execution and are removed after outputs have been materialized.
    """
    def __init__(self, compiled: GraphCompiledDefinition, *, rag=None, agent=None,
                 stage_catalog=None, logger: ExecutionLogger | None = None,
                 user_id: str | None = None, index_registry=None,
                 transport: TransferManager | None = None,
                 transfer_root: str | None = None):
        self.compiled = compiled
        self.rag = rag
        self.agent = agent
        self.catalog = stage_catalog if stage_catalog is not None else standard_catalog()
        self.logger = logger
        self.user_id = user_id
        self.index_registry = index_registry
        self.transport = transport
        self.transfer_root = transfer_root
        # Re-validate against precisely the runtime catalog before any work.
        GraphCompiledDefinition.from_dict(compiled.to_dict(), stage_catalog=self.catalog)

    def _make_transport(self, config):
        if self.transport is not None:
            return self.transport
        transfer_mode = config.get("mode", "in_process")
        # Endpoint mode governs Stage invocation. The local envelope manager remains
        # responsible for checksummed, execution-scoped data handoff inside the orchestrator.
        if transfer_mode == "endpoint":
            transfer_mode = "json"
        return TransferManager(
            mode=transfer_mode,
            inline_threshold_bytes=config.get("inline_threshold_bytes", 256 * 1024),
            max_payload_bytes=config.get("max_payload_bytes", 64 * 1024 * 1024),
            artifact_root=self.transfer_root,
            observer=self._observe_transfer if self.logger is not None else None,
        )

    def _observe_transfer(self, event):
        if self.logger is not None:
            self.logger.emit(**{**event, "user_id": self.user_id,
                                "pipeline_id": self.compiled.name})

    def run(self, inputs=None, *, cancel_event=None):
        if inputs is not None and (not isinstance(inputs, dict) or any(not isinstance(k, str) for k in inputs)):
            raise ConfigurationError("Graph external inputs must be a mapping with string keys")
        inputs = inputs or {}
        data = self.compiled.normalized
        config = data["pipeline"]["config"]
        transfer_config = config.get("transport", {})
        transfer = self._make_transport(transfer_config)
        links = {edge["to"]: edge["from"] for edge in data["connections"]}
        methods = {stage["id"]: stage["method"] for stage in data["stages"]}
        stage_output_contracts: dict[str, dict[str, PortContract]] = {}
        stages = []

        for spec in data["stages"]:
            sid, kind, stage_config = spec["id"], (spec["type"], spec["method"]), spec["config"]
            method_spec = self.catalog.get(kind)
            schemas = spec.get("schemas", {})
            incoming = {port: PortContract(contract.kind, contract.version,
                        schemas.get("inputs", {}).get(port, contract.extension))
                        for port, contract in method_spec.inputs.items()}
            outgoing = {port: PortContract(contract.kind, contract.version,
                        schemas.get("outputs", {}).get(port, contract.extension))
                        for port, contract in method_spec.outputs.items()}
            stage_output_contracts[sid] = outgoing
            if method_spec.processor is None:
                raise ConfigurationError(f"Stage '{sid}': trusted processor not registered")
            predecessors = tuple(sorted({edge["from"].split(".")[0]
                for edge in data["connections"] if edge["to"].startswith(sid + ".")}))
            endpoint_cfg = spec.get("endpoint")
            remote_client = None
            if endpoint_cfg:
                remote_client = RemoteStageClient(
                    endpoint_cfg["url"], expected_outputs=outgoing,
                    token_env=endpoint_cfg.get("token_env"),
                    timeout_seconds=endpoint_cfg.get("timeout_seconds", 15.0),
                    max_request_bytes=endpoint_cfg.get("max_request_bytes", 1_048_576),
                    max_response_bytes=endpoint_cfg.get("max_response_bytes", 4_194_304),
                    allow_insecure_local=endpoint_cfg.get("allow_insecure_local", False))
            elif transfer_config.get("mode") == "endpoint":
                raise ConfigurationError(f"Stage '{sid}' requires an endpoint in endpoint transport mode")

            def execute(payload, sid=sid, method_spec=method_spec, stage_config=stage_config,
                        incoming=incoming, outgoing=outgoing, remote_client=remote_client):
                if cancel_event is not None and cancel_event.is_set():
                    raise ComponentError("Graph cancelled")
                ports = {}
                for port, contract in incoming.items():
                    source_ref = links.get(f"{sid}.{port}")
                    if source_ref is None:
                        raise ConfigurationError(f"Stage '{sid}' input '{port}' has no source")
                    upstream, upstream_port = source_ref.split(".")
                    envelope = payload["dependencies"][upstream][upstream_port]
                    if not isinstance(envelope, TransferEnvelope):
                        # This indicates an internal scheduler/runtime mismatch,
                        # never silently accept an untracked object.
                        raise ComponentError(f"Stage '{sid}.{port}' received an untracked payload")
                    value = transfer.receive(
                        envelope, execution_id=payload["execution_id"],
                        expected_contract=contract, target_stage=sid, target_port=port,
                        expected_source_stage=upstream, expected_source_port=upstream_port)
                    ports[port] = value
                execution_id = payload["execution_id"]
                context = TrustedExecutionContext(sid, execution_id, inputs,
                    self.rag, self.agent, cancel_event, self.index_registry, self.user_id)
                call_started = time.perf_counter()
                if remote_client is not None:
                    if self.logger is not None:
                        self.logger.emit(event="remote_stage_started", trace_id=execution_id,
                            execution_id=execution_id, user_id=self.user_id, pipeline_id=self.compiled.name,
                            stage_id=sid, method_id=f"{method_spec.stage_type}/{method_spec.method}", transport="http_endpoint")
                    try:
                        remote_inputs = inputs if method_spec.stage_type == "input" and method_spec.method in {"external", "json", "query", "index-handle"} else ports
                        result = remote_client.invoke(f"{method_spec.stage_type}/{method_spec.method}",
                            inputs=remote_inputs, config=stage_config, trace_id=execution_id,
                            idempotency_key=f"{execution_id}:{sid}")
                    except Exception as exc:
                        if self.logger is not None:
                            self.logger.emit(event="remote_stage_failed", trace_id=execution_id,
                                execution_id=execution_id, user_id=self.user_id, pipeline_id=self.compiled.name,
                                stage_id=sid, method_id=f"{method_spec.stage_type}/{method_spec.method}",
                                transport="http_endpoint", duration_seconds=time.perf_counter()-call_started,
                                error_type=type(exc).__name__)
                        raise
                    if self.logger is not None:
                        self.logger.emit(event="remote_stage_finished", trace_id=execution_id,
                            execution_id=execution_id, user_id=self.user_id, pipeline_id=self.compiled.name,
                            stage_id=sid, method_id=f"{method_spec.stage_type}/{method_spec.method}",
                            transport="http_endpoint", duration_seconds=time.perf_counter()-call_started)
                else:
                    result = method_spec.processor(ports, stage_config, context)
                if not isinstance(result, dict) or set(result) != set(outgoing):
                    raise ComponentError(f"Stage '{sid}' must return exactly the declared output ports")
                transferred = {}
                for port, contract in outgoing.items():
                    contract.validate(result[port], stage=sid, port=port)
                    transferred[port] = transfer.publish(result[port],
                        execution_id=payload["execution_id"], source_stage=sid,
                        source_port=port, contract=contract)
                return transferred

            stages.append(GraphStage(sid, execute, predecessors,
                max_attempts=spec["retry"].get("max_attempts", 1),
                backoff_seconds=spec["retry"].get("backoff_seconds", 0)))

        started = time.perf_counter()
        graph = StageGraph(stages, max_workers=config["max_workers"],
                           fail_fast=config["fail_fast"])

        def observer(event):
            if self.logger is not None:
                self.logger.emit(**{**event, "user_id": self.user_id,
                    "pipeline_id": self.compiled.name,
                    "method_id": methods.get(event.get("stage_id"), "")})

        try:
            outcome = graph.run(cancel_event=cancel_event,
                                observer=observer if self.logger is not None else None)
            execution_id = next((diag.get("execution_id") for diag in outcome.diagnostics.values()
                                 if diag.get("execution_id")), None)
            published = {}
            for output in data["outputs"]:
                sid, port = output["from"].split(".")
                if sid not in outcome.outputs:
                    continue
                envelope = outcome.outputs[sid][port]
                if not isinstance(envelope, TransferEnvelope):
                    raise ComponentError(f"Pipeline output '{output['name']}' is not a transfer envelope")
                published[output["name"]] = transfer.receive(
                    envelope, execution_id=execution_id,
                    expected_contract=stage_output_contracts[sid][port],
                    target_stage="$output", target_port=output["name"],
                    expected_source_stage=sid, expected_source_port=port)
            diagnostics = {
                "stage_order": outcome.execution_order,
                "errors": outcome.errors,
                "fail_fast": graph.fail_fast,
                "failed_stages": [sid for sid, item in outcome.diagnostics.items() if item["state"] == "failed"],
                "skipped_stages": [sid for sid, item in outcome.diagnostics.items()
                                   if item["state"] in {"skipped", "blocked", "cancelled"}],
                "duration_seconds": time.perf_counter() - started,
                "stages": outcome.diagnostics,
                "plan_fingerprint": self.compiled.fingerprint,
                "transfer": transfer.snapshot(),
            }
            return GraphExecution(outcome.status, published, diagnostics, outcome.causes)
        finally:
            # Artifact transfer is execution-scoped. Cleanup must happen on both
            # success and failure; cleanup exceptions are intentionally visible.
            transfer.close_execution()
