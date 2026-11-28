"""Optional dependency-free OTLP/HTTP JSON span export for RCAG execution events.

Only allow-listed, sanitized execution metadata is exported. Prompts, document
bodies, retrieved text, model responses and credentials are never span attributes.
The exporter is opt-in and raises on export failure so deployments can choose
whether observability is fail-open or fail-closed at their integration boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from threading import RLock

from .core import ComponentError, ConfigurationError, RetryableComponentError
from .observability import ExecutionLogger


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _loopback(host: str | None) -> bool:
    if not host:
        return False
    host = host.casefold().rstrip(".")
    if host == "localhost":
        return True
    try:
        import ipaddress
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _valid_endpoint(endpoint: str, allow_insecure_local: bool) -> str:
    if type(allow_insecure_local) is not bool:
        raise ConfigurationError("allow_insecure_local must be a boolean")
    if not isinstance(endpoint, str) or len(endpoint) > 2048:
        raise ConfigurationError("OTLP endpoint must be a URL no longer than 2048 characters")
    try:
        parsed = urllib.parse.urlsplit(endpoint)
        _ = parsed.port
    except ValueError as exc:
        raise ConfigurationError("OTLP endpoint URL is malformed") from exc
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ConfigurationError("OTLP endpoint must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None or parsed.fragment:
        raise ConfigurationError("OTLP endpoint must not contain userinfo or a URL fragment")
    if parsed.scheme != "https" and not (allow_insecure_local and _loopback(parsed.hostname)):
        raise ConfigurationError("OTLP endpoint must use HTTPS; HTTP is allowed only for explicitly enabled loopback testing")
    return endpoint


def _attribute(key: str, value):
    if isinstance(value, bool):
        wrapped = {"boolValue": value}
    elif isinstance(value, int) and not isinstance(value, bool):
        wrapped = {"intValue": str(value)}
    elif isinstance(value, float):
        wrapped = {"doubleValue": value}
    else:
        wrapped = {"stringValue": str(value)}
    return {"key": key, "value": wrapped}


def _trace_id(value: str) -> str:
    if re.fullmatch(r"[0-9a-fA-F]{32}", value) and value.casefold() != "0" * 32:
        return value.casefold()
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:32]


class OTLPHTTPSpanLogger:
    """Turn paired ``stage_started``/``stage_finished`` events into OTLP spans.

    Usage is explicit, e.g. ``GraphRuntime(..., observer=logger.emit)``. This
    class does not patch global logging and has no network side effects until an
    event is emitted. Use an HTTPS collector endpoint in production.
    """
    def __init__(self, endpoint: str, *, service_name: str = "rcag",
                 service_version: str = "2.10.0", token_env: str | None = None,
                 timeout_seconds: float = 5.0, max_payload_bytes: int = 1_048_576,
                 allow_insecure_local: bool = False, opener=None):
        self.endpoint = _valid_endpoint(endpoint, allow_insecure_local)
        if not isinstance(service_name, str) or not service_name.strip() or len(service_name) > 128:
            raise ConfigurationError("service_name must be a non-empty string of at most 128 characters")
        if not isinstance(service_version, str) or not service_version.strip() or len(service_version) > 64:
            raise ConfigurationError("service_version must be a non-empty string of at most 64 characters")
        if token_env is not None and (not isinstance(token_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token_env)):
            raise ConfigurationError("token_env must be an environment variable name")
        if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool) or not 0.1 <= timeout_seconds <= 60:
            raise ConfigurationError("timeout_seconds must be between 0.1 and 60")
        if type(max_payload_bytes) is not int or not 1 <= max_payload_bytes <= 16 * 1024 * 1024:
            raise ConfigurationError("max_payload_bytes must be between 1 byte and 16 MiB")
        self.service_name = service_name.strip()
        self.service_version = service_version.strip()
        self.token_env = token_env
        self.timeout_seconds = float(timeout_seconds)
        self.max_payload_bytes = max_payload_bytes
        self._opener = opener or urllib.request.build_opener(_NoRedirectHandler())
        self._active: dict[tuple[str, str, str, str], tuple[int, dict]] = {}
        self._lock = RLock()

    @staticmethod
    def _key(event: dict) -> tuple[str, str, str, str]:
        return (str(event.get("trace_id") or event.get("execution_id") or "unknown"),
                str(event.get("execution_id") or "unknown"),
                str(event.get("stage_id") or "unknown"),
                str(event.get("method_id") or "unknown"))

    def emit(self, **event):
        safe = ExecutionLogger.sanitize_event(event)
        kind = event.get("event")
        key = self._key(event)
        now_ns = time.time_ns()
        if kind == "stage_started":
            with self._lock:
                self._active[key] = (now_ns, safe)
            return safe
        if kind != "stage_finished":
            return safe
        with self._lock:
            prior = self._active.pop(key, None)
        duration = safe.get("duration_seconds")
        if prior is not None:
            start_ns, start_event = prior
        else:
            if not isinstance(duration, (int, float)) or isinstance(duration, bool) or duration < 0:
                duration = 0.0
            start_ns = max(0, now_ns - int(float(duration) * 1_000_000_000))
            start_event = safe
        end_ns = max(start_ns, now_ns)
        trace = key[0]
        trace_hex = _trace_id(trace)
        span_material = f"{trace}:{key[1]}:{key[2]}:{key[3]}:{start_ns}:{end_ns}"
        span_hex = hashlib.sha256(span_material.encode()).hexdigest()[:16]
        if span_hex == "0" * 16:
            span_hex = "0000000000000001"
        state = safe.get("state", "unknown")
        status_code = 1 if state == "succeeded" else (2 if state == "failed" else 0)
        attributes = []
        # Explicitly allow-list span attributes; do not export user IDs or payload fields.
        for field, attr in (("execution_id", "rcag.execution_id"), ("pipeline_id", "rcag.pipeline_id"),
                            ("stage_id", "rcag.stage_id"), ("method_id", "rcag.method_id"),
                            ("state", "rcag.state"), ("attempts", "rcag.attempts"),
                            ("error_type", "error.type"), ("transport", "rcag.transport"),
                            ("payload_bytes", "rcag.payload_bytes"), ("contract_kind", "rcag.contract.kind"),
                            ("contract_version", "rcag.contract.version")):
            value = safe.get(field, start_event.get(field))
            if value is not None:
                attributes.append(_attribute(attr, value))
        name_parts = ["rcag.stage", key[2], key[3]]
        span = {"traceId": trace_hex, "spanId": span_hex, "name": ".".join(name_parts)[:256],
                "kind": 1, "startTimeUnixNano": str(start_ns), "endTimeUnixNano": str(end_ns),
                "attributes": attributes, "status": {"code": status_code}}
        body = {"resourceSpans": [{"resource": {"attributes": [
                    _attribute("service.name", self.service_name),
                    _attribute("service.version", self.service_version)]},
                "scopeSpans": [{"scope": {"name": "rcag", "version": self.service_version}, "spans": [span]}]}]}
        encoded = json.dumps(body, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(encoded) > self.max_payload_bytes:
            raise ComponentError("OTLP span payload exceeds max_payload_bytes")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token_env:
            token = os.environ.get(self.token_env)
            if not token:
                raise ConfigurationError(f"Required OTLP token environment variable '{self.token_env}' is not set")
            if "\r" in token or "\n" in token:
                raise ConfigurationError("OTLP token contains invalid header characters")
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(self.endpoint, data=encoded, headers=headers, method="POST")
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                status = getattr(response, "status", response.getcode())
                if not 200 <= status < 300:
                    if status == 429 or 500 <= status <= 599:
                        raise RetryableComponentError(f"OTLP collector returned transient HTTP status {status}")
                    raise ComponentError(f"OTLP collector returned HTTP status {status}")
                response.read(4096)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or 500 <= exc.code <= 599:
                raise RetryableComponentError(f"OTLP collector returned transient HTTP status {exc.code}") from exc
            raise ComponentError(f"OTLP collector returned HTTP status {exc.code}; redirects are not followed") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RetryableComponentError(f"OTLP export failed ({type(exc).__name__})") from exc
        return safe

    def pending_span_count(self) -> int:
        """Return count of started spans not yet closed (useful for shutdown diagnostics)."""
        with self._lock:
            return len(self._active)
