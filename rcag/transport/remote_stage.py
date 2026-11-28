"""Secure-by-default client for explicitly configured remote Stage endpoints.

The client is opt-in and is never constructed from pipeline YAML. Endpoint URLs
are trusted deployment configuration; public endpoints require HTTPS. Only
JSON-compatible values may cross this boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping, Sequence

from ..core import ComponentError, ConfigurationError, RetryableComponentError
from .codec import SafeJSONCodec

_PROTOCOL_VERSION = 1
_STAGE_METHOD = re.compile(r"^[a-z][a-z0-9_-]*/[a-z][a-z0-9_-]*$")
_TRACE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject redirects so bearer credentials are never forwarded elsewhere."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_loopback(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.casefold().rstrip(".")
    if host == "localhost":
        return True
    try:
        import ipaddress
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_endpoint(endpoint: str, *, allow_insecure_local: bool) -> str:
    if not isinstance(endpoint, str) or len(endpoint) > 2048:
        raise ConfigurationError("Remote endpoint must be a URL no longer than 2048 characters")
    try:
        parsed = urllib.parse.urlsplit(endpoint)
        _ = parsed.port  # force malformed/out-of-range port validation
    except ValueError as exc:
        raise ConfigurationError("Remote endpoint URL is malformed") from exc
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ConfigurationError("Remote endpoint must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        raise ConfigurationError("Remote endpoint must not contain userinfo or a URL fragment")
    if parsed.scheme != "https" and not (allow_insecure_local and _is_loopback(parsed.hostname)):
        raise ConfigurationError("Remote endpoint must use HTTPS; HTTP is allowed only for explicitly enabled loopback testing")
    return endpoint


def _reject_json_constant(value: str):
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


class RemoteStageClient:
    """Invoke one trusted remote Stage/Method over a bounded JSON protocol.

    Protocol request::

        {"protocol_version": 1, "stage_method_id": "retrieval/hyde",
         "trace_id": "...", "idempotency_key": "...", "inputs": {}, "config": {}}

    Protocol response::

        {"protocol_version": 1, "trace_id": "...", "outputs": {}}

    The server must authenticate callers, validate its own Stage contracts, and
    honor Idempotency-Key for side-effecting methods. This client deliberately
    does not implement retries; transient errors are marked RetryableComponentError
    so a caller can apply an explicit per-stage retry policy.
    """
    def __init__(self, endpoint: str, *, expected_outputs: Sequence[str] | Mapping[str, Any],
                 token_env: str | None = None, timeout_seconds: float = 15.0,
                 max_request_bytes: int = 1_048_576, max_response_bytes: int = 4_194_304,
                 allow_insecure_local: bool = False, opener=None):
        if type(allow_insecure_local) is not bool:
            raise ConfigurationError("allow_insecure_local must be a boolean")
        self.endpoint = _validate_endpoint(endpoint, allow_insecure_local=allow_insecure_local)
        if isinstance(expected_outputs, Mapping):
            outputs = tuple(expected_outputs)
            contracts = dict(expected_outputs)
            if any(not callable(getattr(contract, "validate", None)) for contract in contracts.values()):
                raise ConfigurationError("expected_outputs mapping values must be PortContract-like objects")
        elif isinstance(expected_outputs, (list, tuple, set, frozenset)):
            outputs = tuple(expected_outputs)
            contracts = {}
        else:
            raise ConfigurationError("expected_outputs must be a non-empty sequence or contract mapping")
        if not outputs or len(outputs) != len(set(outputs)) or any(not isinstance(v, str) or not v.isidentifier() for v in outputs):
            raise ConfigurationError("expected_outputs must contain unique port identifiers")
        if token_env is not None and (not isinstance(token_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token_env)):
            raise ConfigurationError("token_env must be an environment variable name")
        if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool) or not 0.1 <= timeout_seconds <= 300:
            raise ConfigurationError("timeout_seconds must be between 0.1 and 300")
        for name, value in (("max_request_bytes", max_request_bytes), ("max_response_bytes", max_response_bytes)):
            if type(value) is not int or not 1 <= value <= 64 * 1024 * 1024:
                raise ConfigurationError(f"{name} must be between 1 byte and 64 MiB")
        self.expected_outputs = frozenset(outputs)
        self.expected_contracts = contracts
        self.token_env = token_env
        self.timeout_seconds = float(timeout_seconds)
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self._opener = opener or urllib.request.build_opener(_NoRedirectHandler())
        self._codec = SafeJSONCodec(max_depth=64, max_nodes=100_000)

    def invoke(self, stage_method_id: str, *, inputs: Mapping[str, Any], config: Mapping[str, Any] | None = None,
               trace_id: str, idempotency_key: str | None = None) -> dict[str, Any]:
        if not isinstance(stage_method_id, str) or not _STAGE_METHOD.fullmatch(stage_method_id):
            raise ConfigurationError("stage_method_id must use the 'stage/method' identifier format")
        if not isinstance(trace_id, str) or not _TRACE_ID.fullmatch(trace_id):
            raise ConfigurationError("trace_id must be 1..128 safe characters")
        if not isinstance(inputs, Mapping) or (config is not None and not isinstance(config, Mapping)):
            raise ConfigurationError("Remote stage inputs and config must be mappings")
        effective_config = dict(config) if config is not None else {}
        if any(not isinstance(k, str) for k in effective_config):
            raise ConfigurationError("Remote Stage config keys must be strings")
        try:
            json.dumps(effective_config, ensure_ascii=False, allow_nan=False)
            wire_inputs = json.loads(self._codec.dumps(dict(inputs)).decode("utf-8"))
        except (TypeError, ValueError, ComponentError) as exc:
            raise ConfigurationError("Remote Stage inputs/config must use supported finite JSON wire values") from exc
        key = idempotency_key or hashlib.sha256(f"{trace_id}:{stage_method_id}".encode()).hexdigest()
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", key):
            raise ConfigurationError("idempotency_key contains unsupported characters")
        payload = {"protocol_version": _PROTOCOL_VERSION, "stage_method_id": stage_method_id,
                   "trace_id": trace_id, "idempotency_key": key,
                   "inputs": wire_inputs, "config": effective_config}
        try:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("Remote Stage payload must contain JSON-compatible finite values") from exc
        if len(encoded) > self.max_request_bytes:
            raise ConfigurationError("Remote Stage request exceeds max_request_bytes")

        headers = {"Content-Type": "application/json", "Accept": "application/json",
                   "X-RCAG-Protocol-Version": str(_PROTOCOL_VERSION), "X-RCAG-Trace-ID": trace_id,
                   "Idempotency-Key": key}
        if self.token_env:
            token = os.environ.get(self.token_env)
            if not token:
                raise ConfigurationError(f"Required authentication token environment variable '{self.token_env}' is not set")
            if "\r" in token or "\n" in token:
                raise ConfigurationError("Authentication token contains invalid header characters")
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(self.endpoint, data=encoded, headers=headers, method="POST")
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                status = getattr(response, "status", response.getcode())
                if status != 200:
                    if status == 429 or 500 <= status <= 599:
                        raise RetryableComponentError(f"Remote Stage returned transient HTTP status {status}")
                    raise ComponentError(f"Remote Stage returned HTTP status {status}")
                content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().casefold()
                if content_type != "application/json":
                    raise ComponentError("Remote Stage response Content-Type must be application/json")
                body = response.read(self.max_response_bytes + 1)
        except urllib.error.HTTPError as exc:
            status = exc.code
            if status == 429 or 500 <= status <= 599:
                raise RetryableComponentError(f"Remote Stage returned transient HTTP status {status}") from exc
            raise ComponentError(f"Remote Stage returned HTTP status {status}; redirects are not followed") from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            raise RetryableComponentError(f"Remote Stage transport failed ({type(exc).__name__})") from exc
        if len(body) > self.max_response_bytes:
            raise ComponentError("Remote Stage response exceeds max_response_bytes")
        try:
            decoded = json.loads(body.decode("utf-8"), parse_constant=_reject_json_constant,
                                 object_pairs_hook=_reject_duplicate_keys)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ComponentError("Remote Stage response is not valid finite JSON") from exc
        if not isinstance(decoded, dict) or set(decoded) != {"protocol_version", "trace_id", "outputs"}:
            raise ComponentError("Remote Stage response envelope is invalid")
        if decoded["protocol_version"] != _PROTOCOL_VERSION or decoded["trace_id"] != trace_id:
            raise ComponentError("Remote Stage protocol version or trace ID mismatch")
        try:
            outputs = self._codec.loads(json.dumps(decoded["outputs"], ensure_ascii=False, allow_nan=False).encode("utf-8"))
        except (TypeError, ValueError, ComponentError) as exc:
            raise ComponentError("Remote Stage outputs are not a valid RCAG safe-wire payload") from exc
        if not isinstance(outputs, dict) or set(outputs) != self.expected_outputs:
            raise ComponentError("Remote Stage output ports do not match the declared output contract")
        for name, contract in self.expected_contracts.items():
            contract.validate(outputs[name], stage=stage_method_id, port=name)
        return outputs


class RemoteStageProcessor:
    """Callable adapter matching the RCAG (ports, config, trusted_context) signature."""
    def __init__(self, client: RemoteStageClient, stage_method_id: str, *, spec=None):
        if not isinstance(client, RemoteStageClient):
            raise ConfigurationError("client must be a RemoteStageClient")
        if not isinstance(stage_method_id, str) or not _STAGE_METHOD.fullmatch(stage_method_id):
            raise ConfigurationError("stage_method_id must use the 'stage/method' identifier format")
        if spec is not None and (getattr(spec, "stage_type", None), getattr(spec, "method", None)) != tuple(stage_method_id.split("/", 1)):
            raise ConfigurationError("Remote Stage spec identity does not match stage_method_id")
        self.client = client
        self.stage_method_id = stage_method_id
        self.spec = spec

    def __call__(self, ports: Mapping[str, Any], config: Mapping[str, Any], context) -> dict[str, Any]:
        trace_id = getattr(context, "execution_id", None)
        stage_id = getattr(context, "stage_id", self.stage_method_id)
        if not isinstance(trace_id, str) or not trace_id:
            raise ConfigurationError("Remote Stage context requires an execution_id")
        if self.spec is not None:
            if not isinstance(ports, Mapping) or set(ports) != set(self.spec.inputs):
                raise ConfigurationError("Remote Stage input ports do not match the local contract")
            if not isinstance(config, Mapping):
                raise ConfigurationError("Remote Stage config must be a mapping")
            unknown = set(config) - self.spec.config_schema.keys()
            missing = self.spec.required_config - set(config)
            if unknown or missing:
                raise ConfigurationError(f"Remote Stage config mismatch; unknown={sorted(unknown)}, missing={sorted(missing)}")
            for name, contract in self.spec.inputs.items():
                contract.validate(ports[name], stage=stage_id, port=name)
            for name, value in config.items():
                typ = self.spec.config_schema[name]
                if not isinstance(value, typ) or (type(value) is bool and typ in (int, float)):
                    raise ConfigurationError(f"Remote Stage config.{name} has the wrong type")
        stable_key = hashlib.sha256(f"{trace_id}:{stage_id}:{self.stage_method_id}".encode()).hexdigest()
        return self.client.invoke(self.stage_method_id, inputs=ports, config=config,
                                  trace_id=trace_id, idempotency_key=stable_key)


def create_remote_stage_processor(stage_method_id: str, endpoint: str, *, catalog=None,
                                  token_env: str | None = None, timeout_seconds: float = 15.0,
                                  max_request_bytes: int = 1_048_576, max_response_bytes: int = 4_194_304,
                                  allow_insecure_local: bool = False) -> RemoteStageProcessor:
    """Create a remote adapter using output ports from a trusted local catalog.

    This is a Python API only; YAML cannot create remote endpoints or inject
    credentials. The caller must register the returned processor in a trusted
    catalog/StageMethod and must provision authentication on the remote server.
    """
    if not isinstance(stage_method_id, str) or not _STAGE_METHOD.fullmatch(stage_method_id):
        raise ConfigurationError("stage_method_id must use the 'stage/method' identifier format")
    if catalog is None:
        from ..stage_catalog import standard_catalog
        catalog = standard_catalog()
    stage_type, method = stage_method_id.split("/", 1)
    spec = catalog.get((stage_type, method))
    client = RemoteStageClient(endpoint, expected_outputs=spec.outputs, token_env=token_env,
                               timeout_seconds=timeout_seconds, max_request_bytes=max_request_bytes,
                               max_response_bytes=max_response_bytes, allow_insecure_local=allow_insecure_local)
    return RemoteStageProcessor(client, stage_method_id, spec=spec)
