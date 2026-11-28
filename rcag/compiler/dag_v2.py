"""Schema-v2 explicit-port compiler. No dynamic imports or arbitrary YAML callables.

Compiled graph execution delegates to the *existing* StageGraph scheduler. The
allow-list is deliberately small: other methods need a real stage adapter and
matching tests before being published.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any
from ..core import ConfigurationError
from ..graph import GraphStage, StageGraph

# Backwards-compatible aliases, sourced from the same declarative stage catalog.
from ..stage_catalog import load_builtin_definitions
_STAGE_SPECS = load_builtin_definitions()
_BUILTIN_TYPES = {"str": str, "int": int, "float": float, "bool": bool, "number": (int, float)}
PORTS = {tuple(key.split("/")): (spec["inputs"], spec["outputs"])
         for key, spec in _STAGE_SPECS.items()}
CONFIG = {tuple(key.split("/")): {name: _BUILTIN_TYPES[typ] for name, typ in spec["config"].items()}
          for key, spec in _STAGE_SPECS.items()}
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")

def _check_keys(mapping, keys, label):
    if not isinstance(mapping, dict) or any(not isinstance(k, str) for k in mapping):
        raise ConfigurationError(f"{label} must be a string-keyed mapping")
    unexpected = set(mapping) - set(keys)
    if unexpected:
        raise ConfigurationError(f"{label}: unknown keys {sorted(unexpected)}")

@dataclass(frozen=True)
class GraphCompiledDefinition:
    name: str
    normalized: dict[str, Any]
    fingerprint: str
    schema_version: int = 2

    @property
    def execution_plan(self):
        return self.normalized

    def to_dict(self):
        return {"name": self.name, "normalized": self.normalized,
                "fingerprint": self.fingerprint, "schema_version": 2}

    @classmethod
    def from_dict(cls, data, *, stage_catalog=None):
        if data.get("schema_version") != 2:
            raise ConfigurationError("Compiled DAG schema_version must be 2")
        compiled = compile_graph_definition(data["normalized"], stage_catalog=stage_catalog)
        if data.get("fingerprint") != compiled.fingerprint or data.get("name") != compiled.name:
            raise ConfigurationError("Compiled DAG fingerprint/identity does not match its definition")
        return compiled

def compile_graph_definition(data: dict, *, stage_catalog=None) -> GraphCompiledDefinition:
    from ..stage_catalog import standard_catalog
    from ..contracts.dynamic import compatible, PortContract
    catalog = stage_catalog if stage_catalog is not None else standard_catalog()
    _check_keys(data, {"schema_version", "pipeline", "stages", "connections", "outputs"}, "root")
    if data.get("schema_version") not in ("2", 2):
        raise ConfigurationError("Explicit DAG requires schema_version '2'")
    p = data.get("pipeline")
    _check_keys(p, {"id", "config"}, "pipeline")
    name = p.get("id")
    if not isinstance(name, str) or not _ID.fullmatch(name):
        raise ConfigurationError("pipeline.id must be a stable identifier")
    cfg = p.get("config", {})
    _check_keys(cfg, {"max_workers", "fail_fast", "transport"}, "pipeline.config")
    workers = cfg.get("max_workers", 1)
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ConfigurationError("pipeline.config.max_workers must be an integer in 1..32")
    if type(cfg.get("fail_fast", True)) is not bool:
        raise ConfigurationError("pipeline.config.fail_fast must be boolean")
    transfer = cfg.get("transport")
    mode = transfer.get("mode", "in_process") if isinstance(transfer, dict) else "in_process"
    normalized_transfer = None
    default_endpoint_cfg = transfer.get("endpoint") if isinstance(transfer, dict) else None
    if transfer is not None:
        _check_keys(transfer, {"mode", "inline_threshold_bytes", "max_payload_bytes", "endpoint"}, "pipeline.config.transport")
        mode = transfer.get("mode", "in_process")
        if mode not in {"in_process", "json", "artifact", "auto", "endpoint"}:
            raise ConfigurationError("pipeline.config.transport.mode must be in_process, json, artifact, auto or endpoint")
        inline = transfer.get("inline_threshold_bytes", 256 * 1024)
        maximum = transfer.get("max_payload_bytes", 64 * 1024 * 1024)
        if type(inline) is not int or inline < 1:
            raise ConfigurationError("pipeline.config.transport.inline_threshold_bytes must be a positive integer")
        if type(maximum) is not int or maximum < 1 or maximum > 1024 * 1024 * 1024:
            raise ConfigurationError("pipeline.config.transport.max_payload_bytes must be in 1..1073741824")
        if inline > maximum:
            raise ConfigurationError("transport inline threshold cannot exceed max payload bytes")
        normalized_transfer = {"mode": mode, "inline_threshold_bytes": inline, "max_payload_bytes": maximum}
    raw = data.get("stages")
    if not isinstance(raw, list) or not raw:
        raise ConfigurationError("stages must be a nonempty list")
    stages = {}; normalized_stages = []; contracts = {}
    for s in raw:
        _check_keys(s, {"id", "type", "method", "config", "retry", "schemas", "contract_version", "endpoint"}, "stage")
        sid = s.get("id")
        if not isinstance(sid, str) or not _ID.fullmatch(sid) or sid in stages:
            raise ConfigurationError(f"Invalid or duplicate stage ID {sid!r}")
        kind = (s.get("type"), s.get("method"))
        try:
            method_spec = catalog.get(kind)
        except ConfigurationError as exc:
            raise ConfigurationError(f"Stage '{sid}': {exc}") from exc
        if s.get("contract_version", method_spec.version) != method_spec.version:
            raise ConfigurationError(f"Stage '{sid}': incompatible contract version {s.get('contract_version')!r}; expected {method_spec.version!r}")
        schema_overrides = s.get("schemas", {})
        _check_keys(schema_overrides, {"inputs", "outputs"}, f"stage '{sid}'.schemas")
        updated_inputs, updated_outputs = dict(method_spec.inputs), dict(method_spec.outputs)
        for direction, port_specs in (("inputs", updated_inputs), ("outputs", updated_outputs)):
            requested = schema_overrides.get(direction, {})
            _check_keys(requested, port_specs, f"stage '{sid}'.schemas.{direction}")
            for port, object_schema in requested.items():
                original = port_specs[port]
                port_specs[port] = PortContract(original.kind, original.version, object_schema)
        contracts[sid] = (updated_inputs, updated_outputs)
        sc = s.get("config", {})
        catalog.validate_config(method_spec, sc, sid)
        retry = s.get("retry", {})
        _check_keys(retry, {"max_attempts", "backoff_seconds"}, f"stage '{sid}'.retry")
        if type(retry.get("max_attempts", 1)) is not int or not 1 <= retry.get("max_attempts", 1) <= 5:
            raise ConfigurationError(f"Stage '{sid}': retry.max_attempts must be 1..5")
        if type(retry.get("backoff_seconds", 0)) not in (int, float) or not 0 <= retry.get("backoff_seconds", 0) <= 10:
            raise ConfigurationError(f"Stage '{sid}': invalid backoff_seconds")
        if kind in {("agent", "bounded-tools"), ("generation", "rag"), ("indexing", "rag-handle")} and retry.get("max_attempts", 1) > 1:
            raise ConfigurationError(f"Stage '{sid}': retries of tool/model actions are not supported")
        endpoint_cfg = s.get("endpoint", default_endpoint_cfg)
        normalized_endpoint = None
        if endpoint_cfg is not None:
            _check_keys(endpoint_cfg, {"url", "token_env", "timeout_seconds", "max_request_bytes", "max_response_bytes", "allow_insecure_local"}, f"stage '{sid}'.endpoint")
            url = endpoint_cfg.get("url")
            if not isinstance(url, str) or not url.strip() or len(url) > 2048:
                raise ConfigurationError(f"Stage '{sid}': endpoint.url must be a non-empty HTTP(S) URL")
            from urllib.parse import urlsplit
            try:
                parsed_endpoint = urlsplit(url)
                _ = parsed_endpoint.port
            except ValueError as exc:
                raise ConfigurationError(f"Stage '{sid}': endpoint.url is malformed") from exc
            if parsed_endpoint.scheme not in {"http", "https"} or not parsed_endpoint.hostname or parsed_endpoint.username is not None or parsed_endpoint.password is not None or parsed_endpoint.fragment or parsed_endpoint.query or parsed_endpoint.path != "/v1/stages/invoke":
                raise ConfigurationError(f"Stage '{sid}': endpoint.url must target /v1/stages/invoke over HTTP(S), without userinfo, query or fragment")
            token_env = endpoint_cfg.get("token_env")
            if token_env is not None and (not isinstance(token_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token_env)):
                raise ConfigurationError(f"Stage '{sid}': endpoint.token_env must be an environment variable name")
            timeout = endpoint_cfg.get("timeout_seconds", 15.0)
            if type(timeout) not in (int, float) or not 0.1 <= timeout <= 300:
                raise ConfigurationError(f"Stage '{sid}': endpoint.timeout_seconds must be in 0.1..300")
            limits = {}
            for key, default in (("max_request_bytes", 1_048_576), ("max_response_bytes", 4_194_304)):
                value = endpoint_cfg.get(key, default)
                if type(value) is not int or not 1 <= value <= 64 * 1024 * 1024:
                    raise ConfigurationError(f"Stage '{sid}': endpoint.{key} must be in 1..64 MiB")
                limits[key] = value
            allow_local = endpoint_cfg.get("allow_insecure_local", False)
            if type(allow_local) is not bool:
                raise ConfigurationError(f"Stage '{sid}': endpoint.allow_insecure_local must be boolean")
            if parsed_endpoint.scheme == "http" and not (allow_local and parsed_endpoint.hostname.casefold().rstrip(".") in {"localhost", "127.0.0.1", "::1"}):
                raise ConfigurationError(f"Stage '{sid}': non-HTTPS endpoints are allowed only for explicitly enabled loopback testing")
            normalized_endpoint = {"url": url, "timeout_seconds": float(timeout), **limits,
                                   "allow_insecure_local": allow_local}
            if token_env is not None:
                normalized_endpoint["token_env"] = token_env
        if mode == "endpoint" and normalized_endpoint is None:
            raise ConfigurationError(f"Stage '{sid}': pipeline transport mode 'endpoint' requires an endpoint: set stage.endpoint.url")
        stages[sid] = kind
        normalized_stages.append({**{"id": sid, "type": kind[0], "method": kind[1], "contract_version": method_spec.version,
                                    "config": sc, "retry": retry},
                                  **({"schemas": schema_overrides} if schema_overrides else {}),
                                  **({"endpoint": normalized_endpoint} if normalized_endpoint else {})})
    edges = data.get("connections", [])
    if not isinstance(edges, list):
        raise ConfigurationError("connections must be a list")
    inputs = {}; deps = {sid: set() for sid in stages}; clean_edges = []
    for edge in edges:
        _check_keys(edge, {"from", "to"}, "connection")
        src, dst = edge.get("from"), edge.get("to")
        if not isinstance(src, str) or not isinstance(dst, str) or src.count(".") != 1 or dst.count(".") != 1:
            raise ConfigurationError(f"Connection requires stage.port endpoints: {edge}")
        src_id, src_port = src.split("."); dst_id, dst_port = dst.split(".")
        if src_id not in stages or dst_id not in stages:
            raise ConfigurationError(f"Connection {src} -> {dst}: unknown stage")
        source_ports = contracts[src_id][1]; target_ports = contracts[dst_id][0]
        if src_port not in source_ports or dst_port not in target_ports:
            raise ConfigurationError(f"Connection {src} -> {dst}: invalid port")
        if not compatible(source_ports[src_port], target_ports[dst_port]):
            raise ConfigurationError(f"Connection {src} -> {dst}: incompatible contracts")
        if (dst_id, dst_port) in inputs:
            raise ConfigurationError(f"Input '{dst}' has multiple providers")
        inputs[dst_id, dst_port] = (src_id, src_port)
        deps[dst_id].add(src_id)
        clean_edges.append({"from": src, "to": dst})
    for sid, kind in stages.items():
        missing = set(contracts[sid][0]) - {port for target, port in inputs if target == sid}
        if missing:
            raise ConfigurationError(f"Stage '{sid}': missing input port(s) {sorted(missing)}")
    outputs = data.get("outputs", [])
    if not isinstance(outputs, list) or not outputs:
        raise ConfigurationError("outputs must be a nonempty list")
    clean_outputs = []; names = set()
    for output in outputs:
        _check_keys(output, {"from", "name"}, "output")
        ref, out_name = output.get("from"), output.get("name")
        if not isinstance(ref, str) or ref.count(".") != 1 or not isinstance(out_name, str) or not _ID.fullmatch(out_name) or out_name in names:
            raise ConfigurationError("Invalid/duplicate pipeline output")
        sid, port = ref.split(".")
        if sid not in stages or port not in contracts[sid][1]:
            raise ConfigurationError(f"Unknown output reference '{ref}'")
        names.add(out_name); clean_outputs.append({"from": ref, "name": out_name})
    # Reuse the existing scheduler's validated topo order. No executable payloads
    # are supplied by YAML; these callables are validation-only placeholders.
    graph = StageGraph([GraphStage(sid, lambda _: None, tuple(sorted(deps[sid]))) for sid in stages])
    if any(not catalog.get(stages[sid]).safe_concurrent for sid in stages) and workers != 1:
        raise ConfigurationError("Graph contains methods not marked concurrency-safe: max_workers must be 1")
    normalized_pipeline_config = {"max_workers": workers, "fail_fast": cfg.get("fail_fast", True)}
    # Omit the default transport key to preserve fingerprints of pre-2.8.3 plans.
    if normalized_transfer is not None:
        normalized_pipeline_config["transport"] = normalized_transfer
    norm = {"schema_version": "2", "pipeline": {"id": name, "config": normalized_pipeline_config},
            "stages": sorted(normalized_stages, key=lambda s: graph.topological_order.index(s["id"])),
            "connections": sorted(clean_edges, key=lambda e: (e["to"], e["from"])),
            "outputs": sorted(clean_outputs, key=lambda e: e["name"])}
    encoded = json.dumps(norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return GraphCompiledDefinition(name, norm, hashlib.sha256(encoded.encode()).hexdigest())
