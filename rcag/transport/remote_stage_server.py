"""Opt-in authenticated HTTP handler for explicitly allow-listed RCAG stages.

The returned handler is suitable for a local test server or mounting behind a
production ASGI/WSGI/TLS gateway. The standard-library HTTP server itself is not
a production TLS server. Only registered trusted processors are callable.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace
from typing import Callable, Iterable

from ..core import ComponentError, ConfigurationError
from .codec import SafeJSONCodec
from .idempotency import SQLiteIdempotencyStore

_PROTOCOL_VERSION = 1
_ROUTE = "/v1/stages/invoke"


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def make_remote_stage_handler(catalog, *, stage_method_ids: Iterable[str], token_env: str,
                              context_factory: Callable | None = None,
                              max_request_bytes: int = 1_048_576,
                              max_response_bytes: int = 4_194_304,
                              idempotency_cache_entries: int = 1024,
                              idempotency_ttl_seconds: int = 300,
                              idempotency_db_path: str | None = None,
                              idempotency_wait_seconds: float = 5.0):
    """Create an authenticated handler with a closed Stage/Method allow-list.

    ``context_factory(stage_method_id, trace_id, request_payload)`` may inject
    trusted runtime dependencies such as a RAGPipeline or IndexRegistry. If it is
    omitted, only methods that do not require those dependencies can execute.

    Successful responses are cached by idempotency key in process memory for a
    bounded TTL by default. Pass ``idempotency_db_path`` to use a durable SQLite
    store shared by all workers opening that database path; entries then survive
    process restarts and concurrent identical requests are serialized across
    processes by transactional leases.
    """
    if catalog is None or not callable(getattr(catalog, "get", None)) or not callable(getattr(catalog, "validate_config", None)):
        raise ConfigurationError("catalog must be a trusted StageCatalog")
    if not isinstance(token_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token_env):
        raise ConfigurationError("token_env must be an environment variable name")
    if context_factory is not None and not callable(context_factory):
        raise ConfigurationError("context_factory must be callable")
    for name, value, maximum in (("max_request_bytes", max_request_bytes, 64 * 1024 * 1024),
                                 ("max_response_bytes", max_response_bytes, 64 * 1024 * 1024)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ConfigurationError(f"{name} must be between 1 byte and 64 MiB")
    if type(idempotency_cache_entries) is not int or not 0 <= idempotency_cache_entries <= 100_000:
        raise ConfigurationError("idempotency_cache_entries must be between 0 and 100000")
    if type(idempotency_ttl_seconds) is not int or not 1 <= idempotency_ttl_seconds <= 86_400:
        raise ConfigurationError("idempotency_ttl_seconds must be between 1 and 86400")
    if isinstance(idempotency_wait_seconds, bool) or not isinstance(idempotency_wait_seconds, (int, float)) or not math.isfinite(idempotency_wait_seconds) or not 0 <= idempotency_wait_seconds <= 60:
        raise ConfigurationError("idempotency_wait_seconds must be between 0 and 60")
    if idempotency_db_path is not None and idempotency_cache_entries == 0:
        raise ConfigurationError("idempotency_db_path requires idempotency_cache_entries to be non-zero")
    store = None
    if idempotency_db_path is not None:
        if isinstance(idempotency_db_path, (str, os.PathLike)):
            idempotency_db_path = os.fspath(idempotency_db_path)
        store = SQLiteIdempotencyStore(idempotency_db_path)
    allowed = frozenset(stage_method_ids)
    if not allowed:
        raise ConfigurationError("stage_method_ids must be a non-empty explicit allow-list")
    specs = {}
    for item in allowed:
        if not isinstance(item, str) or item.count("/") != 1:
            raise ConfigurationError("Stage method IDs must use 'stage/method' format")
        stage_type, method = item.split("/", 1)
        specs[item] = catalog.get((stage_type, method))
        if not callable(specs[item].processor):
            raise ConfigurationError(f"Stage method '{item}' has no trusted processor")

    cache = OrderedDict()
    cache_lock = threading.RLock()
    key_locks = {}
    codec = SafeJSONCodec(max_depth=64, max_nodes=100_000)

    class RemoteStageRequestHandler(BaseHTTPRequestHandler):
        server_version = "RCAGStageEndpoint/1"
        sys_version = ""

        def log_message(self, _format, *_args):
            # Do not emit URLs, payloads or headers through BaseHTTPRequestHandler.
            return

        def _respond(self, status: int, payload: dict):
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
            if len(raw) > max_response_bytes:
                status = 500
                raw = b'{"error":"response_too_large"}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._respond(405, {"error": "method_not_allowed"})

        def do_POST(self):
            if self.path != _ROUTE:
                self._respond(404, {"error": "not_found"})
                return
            token = os.environ.get(token_env)
            if not token or not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
                self._respond(401, {"error": "unauthorized"})
                return
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().casefold() != "application/json":
                self._respond(415, {"error": "content_type_must_be_json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                length = -1
            if length < 1 or length > max_request_bytes:
                self._respond(413 if length > max_request_bytes else 400, {"error": "invalid_content_length"})
                return
            raw = self.rfile.read(length)
            if len(raw) != length:
                self._respond(400, {"error": "incomplete_body"})
                return
            try:
                payload = json.loads(raw.decode("utf-8"),
                                     parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
                                     object_pairs_hook=_reject_duplicate_keys)
            except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
                self._respond(400, {"error": "invalid_json"})
                return
            required = {"protocol_version", "stage_method_id", "trace_id", "idempotency_key", "inputs", "config"}
            if not isinstance(payload, dict) or set(payload) != required or payload.get("protocol_version") != _PROTOCOL_VERSION:
                self._respond(400, {"error": "invalid_protocol_envelope"})
                return
            stage_method_id = payload.get("stage_method_id")
            trace_id = payload.get("trace_id")
            idem_key = payload.get("idempotency_key")
            if (not isinstance(stage_method_id, str) or stage_method_id not in specs or
                not isinstance(trace_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", trace_id) or
                not isinstance(idem_key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", idem_key) or
                self.headers.get("Idempotency-Key") != idem_key or
                self.headers.get("X-RCAG-Protocol-Version") != str(_PROTOCOL_VERSION) or
                self.headers.get("X-RCAG-Trace-ID") != trace_id or
                not isinstance(payload.get("inputs"), dict) or not isinstance(payload.get("config"), dict)):
                self._respond(400, {"error": "invalid_request_fields"})
                return
            try:
                decoded_inputs = codec.loads(json.dumps(payload["inputs"], ensure_ascii=False, allow_nan=False).encode("utf-8"))
            except (TypeError, ValueError, ComponentError):
                self._respond(400, {"error": "invalid_input_wire_payload"})
                return
            if not isinstance(decoded_inputs, dict):
                self._respond(400, {"error": "inputs_must_decode_to_object"})
                return
            request_hash = hashlib.sha256(raw).hexdigest()
            cache_key = hashlib.sha256((token + ":" + idem_key).encode("utf-8")).hexdigest()

            def process_stage():
                spec = specs[stage_method_id]
                # Source/input stages have no typed ports by design; their named
                # runtime values travel in the request inputs mapping and become
                # StageContext.inputs. All other stages must match their declared IO exactly.
                is_external_source = spec.stage_type == "input"
                if is_external_source:
                    ports = {}
                    context_inputs = decoded_inputs
                else:
                    ports = decoded_inputs
                    context_inputs = {}
                    if set(ports) != set(spec.inputs):
                        return 422, {"error": "input_ports_mismatch"}
                try:
                    catalog.validate_config(spec, payload["config"], stage_method_id)
                    for name, contract in spec.inputs.items():
                        contract.validate(ports[name], stage=stage_method_id, port=name)
                    if context_factory is None:
                        context = SimpleNamespace(execution_id=trace_id, stage_id=stage_method_id, rag=None,
                                                  inputs=context_inputs, index_registry=None, owner_id=None, agent=None, cancel_event=None)
                    else:
                        context_payload = dict(payload)
                        context_payload["inputs"] = context_inputs if is_external_source else ports
                        context = context_factory(stage_method_id, trace_id, context_payload)
                    outputs = spec.processor(ports, payload["config"], context)
                    if not isinstance(outputs, dict) or set(outputs) != set(spec.outputs):
                        raise ComponentError("Processor output ports differ from declared contract")
                    for name, contract in spec.outputs.items():
                        contract.validate(outputs[name], stage=stage_method_id, port=name)
                    # Verify wire compatibility before caching or sending the response.
                    wire_outputs = json.loads(codec.dumps(outputs).decode("utf-8"))
                    response = {"protocol_version": _PROTOCOL_VERSION, "trace_id": trace_id, "outputs": wire_outputs}
                    encoded_response = json.dumps(response, ensure_ascii=False, sort_keys=True,
                                                  separators=(",", ":"), allow_nan=False).encode("utf-8")
                    if len(encoded_response) > max_response_bytes:
                        raise ComponentError("Processor output exceeds remote response size limit")
                except ConfigurationError:
                    return 422, {"error": "stage_configuration_or_contract_error"}
                except ComponentError:
                    return 422, {"error": "stage_execution_or_contract_error"}
                except Exception:
                    # Do not expose exception text, prompt, documents, or stack trace.
                    return 500, {"error": "stage_execution_failed"}
                return 200, response

            if store is not None:
                try:
                    outcome, cached_response = store.acquire(
                        cache_key, request_hash, ttl_seconds=idempotency_ttl_seconds,
                        max_entries=idempotency_cache_entries,
                        wait_seconds=idempotency_wait_seconds)
                except ComponentError:
                    self._respond(503, {"error": "idempotency_store_unavailable"})
                    return
                if outcome == "replay":
                    self._respond(200, cached_response)
                    return
                if outcome == "conflict":
                    self._respond(409, {"error": "idempotency_key_conflict"})
                    return
                if outcome == "busy":
                    self._respond(503, {"error": "idempotency_in_progress"})
                    return
                if outcome == "capacity":
                    self._respond(503, {"error": "idempotency_capacity_exceeded"})
                    return
                status, response = process_stage()
                try:
                    if status == 200:
                        store.complete(cache_key, request_hash, response, ttl_seconds=idempotency_ttl_seconds)
                    else:
                        store.abort(cache_key)
                except ComponentError:
                    self._respond(503, {"error": "idempotency_store_unavailable"})
                    return
                self._respond(status, response)
                return

            if not idempotency_cache_entries:
                status, response = process_stage()
                self._respond(status, response)
                return

            now = time.monotonic()
            with cache_lock:
                for cached_key, cached in list(cache.items()):
                    if cached["expires"] <= now:
                        cache.pop(cached_key, None)
                previous = cache.get(cache_key)
                if previous is not None:
                    if previous["request_hash"] != request_hash:
                        self._respond(409, {"error": "idempotency_key_conflict"})
                        return
                    cache.move_to_end(cache_key)
                    self._respond(200, previous["response"])
                    return
                entry = key_locks.get(cache_key)
                if entry is None:
                    max_inflight_keys = max(64, idempotency_cache_entries * 2)
                    if len(key_locks) >= max_inflight_keys:
                        self._respond(503, {"error": "idempotency_capacity_exceeded"})
                        return
                    entry = {"lock": threading.Lock(), "users": 0}
                    key_locks[cache_key] = entry
                entry["users"] += 1
            try:
                with entry["lock"]:
                    # Another concurrent request with the same key may have completed
                    # while this request waited for the per-key lock.
                    with cache_lock:
                        now = time.monotonic()
                        for cached_key, cached in list(cache.items()):
                            if cached["expires"] <= now:
                                cache.pop(cached_key, None)
                        previous = cache.get(cache_key)
                        if previous is not None:
                            if previous["request_hash"] != request_hash:
                                self._respond(409, {"error": "idempotency_key_conflict"})
                                return
                            cache.move_to_end(cache_key)
                            self._respond(200, previous["response"])
                            return
                    status, response = process_stage()
                    if status == 200:
                        with cache_lock:
                            cache[cache_key] = {"request_hash": request_hash, "response": response,
                                                "expires": time.monotonic() + idempotency_ttl_seconds}
                            cache.move_to_end(cache_key)
                            while len(cache) > idempotency_cache_entries:
                                cache.popitem(last=False)
                    self._respond(status, response)
            finally:
                with cache_lock:
                    entry["users"] -= 1
                    if entry["users"] == 0 and key_locks.get(cache_key) is entry:
                        key_locks.pop(cache_key, None)


    return RemoteStageRequestHandler
