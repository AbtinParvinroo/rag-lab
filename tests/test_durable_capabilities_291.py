"""Tests for durable SQLite idempotency and cross-process IndexRegistry handles."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from rcag.core import ComponentError, ConfigurationError
from rcag.index_handles import IndexHandle, IndexRegistry
from rcag.stage_catalog import standard_catalog
from rcag.transport.codec import SafeJSONCodec
from rcag.transport.idempotency import SQLiteIdempotencyStore
from rcag.transport.remote_stage_server import make_remote_stage_handler

TOKEN_ENV = "RCAG_DURABLE_TEST_TOKEN"
TOKEN = "durable-test-secret-token"


class Accessor:
    def __init__(self, generation="g1"):
        self.generation = generation
        self.closed = 0
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return [query, self.generation]

    def close(self):
        self.closed += 1


@contextmanager
def _server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1/stages/invoke"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _post(url, *, stage_method_id, inputs=None, config=None, trace="trace-1", idem="idem-1"):
    codec = SafeJSONCodec(max_depth=64, max_nodes=100_000)
    wire_inputs = json.loads(codec.dumps(dict(inputs or {})).decode("utf-8"))
    payload = {
        "protocol_version": 1,
        "stage_method_id": stage_method_id,
        "trace_id": trace,
        "idempotency_key": idem,
        "inputs": wire_inputs,
        "config": config or {},
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        url, data=raw, method="POST",
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Content-Type": "application/json",
            "X-RCAG-Protocol-Version": "1",
            "X-RCAG-Trace-ID": trace,
            "Idempotency-Key": idem,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8")), raw
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8")), raw


def test_persistent_idempotency_replays_conflicts_and_releases_failures(monkeypatch, tmp_path):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    db_path = str(tmp_path / "idempotency.sqlite3")
    catalog = standard_catalog()
    calls = []

    def context_factory(stage_method_id, trace_id, payload):
        calls.append((stage_method_id, trace_id, payload["idempotency_key"]))
        return SimpleNamespace(execution_id=trace_id, stage_id=stage_method_id, rag=None,
                               inputs=payload["inputs"], index_registry=None, owner_id=None, agent=None,
                               cancel_event=None)

    kwargs = dict(catalog=catalog, stage_method_ids=["literal/value"], token_env=TOKEN_ENV,
                  context_factory=context_factory, idempotency_db_path=db_path,
                  idempotency_cache_entries=2, idempotency_ttl_seconds=60,
                  idempotency_wait_seconds=0.1)
    with _server(make_remote_stage_handler(**kwargs)) as url:
        status, first, raw = _post(url, stage_method_id="literal/value", config={"value": "alpha"})
        assert status == 200
        assert first["trace_id"] == "trace-1"
        assert SafeJSONCodec().loads(json.dumps(first["outputs"], ensure_ascii=False).encode("utf-8")) == {"value": "alpha"}
        assert len(calls) == 1
        status, replay, _ = _post(url, stage_method_id="literal/value", config={"value": "alpha"})
        assert status == 200
        assert replay == first
        assert len(calls) == 1
        status, conflict, _ = _post(url, stage_method_id="literal/value", config={"value": "beta"})
        assert status == 409
        assert conflict == {"error": "idempotency_key_conflict"}
        assert len(calls) == 1
        status, _failed, _ = _post(url, stage_method_id="literal/value", config={"unknown": "x"}, idem="bad-key")
        assert status == 422
        assert len(calls) == 1
        status, recovered, _ = _post(url, stage_method_id="literal/value", config={"value": "gamma"}, idem="bad-key")
        assert status == 200
        assert recovered["outputs"] != first["outputs"]
        assert len(calls) == 2

    # A fresh handler and HTTP server replay the persisted response without rerunning the stage.
    with _server(make_remote_stage_handler(**kwargs)) as url:
        status, after_restart, _ = _post(url, stage_method_id="literal/value", config={"value": "alpha"})
        assert status == 200
        assert after_restart == first
        assert len(calls) == 2
        status, conflict, _ = _post(url, stage_method_id="literal/value", config={"value": "other"})
        assert status == 409
        assert conflict == {"error": "idempotency_key_conflict"}
        assert len(calls) == 2


def test_persistent_handler_busy_capacity_and_store_failure_responses(monkeypatch, tmp_path):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    catalog = standard_catalog()
    db_path = str(tmp_path / "idempotency.sqlite3")

    class StubStore:
        def __init__(self, _path):
            self.mode = "busy"

        def acquire(self, *_args, **_kwargs):
            return self.mode, None

        def complete(self, *_args, **_kwargs):
            return None

        def abort(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr("rcag.transport.remote_stage_server.SQLiteIdempotencyStore", StubStore)
    handler = make_remote_stage_handler(catalog, stage_method_ids=["literal/value"], token_env=TOKEN_ENV,
                                        idempotency_db_path=db_path)
    with _server(handler) as url:
        status, payload, _ = _post(url, stage_method_id="literal/value", config={"value": "x"})
        assert status == 503
        assert payload == {"error": "idempotency_in_progress"}
        handler_state = None

    # Inspect every acquire outcome through a controllable stub instance.
    for mode, expected in (("conflict", (409, "idempotency_key_conflict")),
                           ("capacity", (503, "idempotency_capacity_exceeded")),
                           ("unavailable", (503, "idempotency_store_unavailable"))):
        class OutcomeStore(StubStore):
            def acquire(self, *_args, **_kwargs):
                if mode == "unavailable":
                    raise ComponentError("store down")
                return mode, None

        monkeypatch.setattr("rcag.transport.remote_stage_server.SQLiteIdempotencyStore", OutcomeStore)
        handler = make_remote_stage_handler(catalog, stage_method_ids=["literal/value"], token_env=TOKEN_ENV,
                                            idempotency_db_path=db_path)
        with _server(handler) as url:
            status, payload, _ = _post(url, stage_method_id="literal/value", config={"value": "x"})
            assert status == expected[0]
            assert payload == {"error": expected[1]}

    class CompleteFailStore(StubStore):
        def acquire(self, *_args, **_kwargs):
            return "acquired", None

        def complete(self, *_args, **_kwargs):
            raise ComponentError("complete failed")

        def abort(self, *_args, **_kwargs):
            raise ComponentError("abort failed")

    monkeypatch.setattr("rcag.transport.remote_stage_server.SQLiteIdempotencyStore", CompleteFailStore)
    handler = make_remote_stage_handler(catalog, stage_method_ids=["literal/value"], token_env=TOKEN_ENV,
                                        idempotency_db_path=db_path)
    with _server(handler) as url:
        status, payload, _ = _post(url, stage_method_id="literal/value", config={"value": "x"})
        assert status == 503
        assert payload == {"error": "idempotency_store_unavailable"}
        status, payload, _ = _post(url, stage_method_id="literal/value", config={"unknown": 1}, idem="bad")
        assert status == 503
        assert payload == {"error": "idempotency_store_unavailable"}


def test_sqlite_idempotency_store_validation_ttl_capacity_and_abort(tmp_path, monkeypatch):
    for path in ("", "   ", 123):
        with pytest.raises(ConfigurationError):
            SQLiteIdempotencyStore(path)
    for kwargs in ({"timeout_seconds": 0}, {"timeout_seconds": True}, {"timeout_seconds": float("nan")},
                   {"poll_interval_seconds": 0}, {"poll_interval_seconds": 6}):
        with pytest.raises(ConfigurationError):
            SQLiteIdempotencyStore(str(tmp_path / "bad.sqlite"), **kwargs)
    directory = tmp_path / "as-directory"
    directory.mkdir()
    with pytest.raises(ComponentError, match="Unable to initialize idempotency store"):
        SQLiteIdempotencyStore(str(directory))

    path = str(tmp_path / "store.sqlite")
    store = SQLiteIdempotencyStore(path)
    for args in (("", "h"), ("k", "")):
        with pytest.raises(ConfigurationError):
            store.acquire(*args, ttl_seconds=10, max_entries=2)
    for kwargs in ({"ttl_seconds": 0, "max_entries": 2}, {"ttl_seconds": 10, "max_entries": 0},
                   {"ttl_seconds": 10, "max_entries": 2, "wait_seconds": -1}):
        with pytest.raises(ConfigurationError):
            store.acquire("k", "h", **kwargs)
    for args, ttl in ((("", "h", {}), 10), (("k", "", {}), 10), (("k", "h", {}), 0)):
        with pytest.raises(ConfigurationError):
            store.complete(*args, ttl_seconds=ttl)
    with pytest.raises(ComponentError, match="not JSON serializable"):
        store.complete("k", "h", {"bad": object()}, ttl_seconds=10)
    with pytest.raises(ConfigurationError):
        store.abort("")

    assert store.acquire("key-1", "hash-1", ttl_seconds=60, max_entries=2) == ("acquired", None)
    assert store.acquire("key-1", "hash-1", ttl_seconds=60, max_entries=2, wait_seconds=0.01) == ("busy", None)
    assert store.acquire("key-1", "different", ttl_seconds=60, max_entries=2) == ("conflict", None)
    store.complete("key-1", "hash-1", {"ok": 1}, ttl_seconds=60)
    assert store.acquire("key-1", "hash-1", ttl_seconds=60, max_entries=2) == ("replay", {"ok": 1})
    assert store.acquire("key-1", "different", ttl_seconds=60, max_entries=2) == ("conflict", None)
    # Completing an already-expired/missing row inserts a completed entry.
    store.complete("orphan", "hash-o", {"orphan": True}, ttl_seconds=60)
    assert store.acquire("orphan", "hash-o", ttl_seconds=60, max_entries=2) == ("replay", {"orphan": True})

    # Capacity evicts the least-recently-used completed entry and rejects
    # overflow when every cached slot is occupied by a pending lease.
    assert store.acquire("key-2", "hash-2", ttl_seconds=60, max_entries=2) == ("acquired", None)
    assert store.acquire("key-3", "hash-3", ttl_seconds=60, max_entries=2) == ("acquired", None)
    assert store.acquire("key-4", "hash-4", ttl_seconds=60, max_entries=2, wait_seconds=0) == ("capacity", None)
    store.abort("key-2")
    assert store.acquire("key-2", "hash-2", ttl_seconds=60, max_entries=2) == ("acquired", None)
    store.complete("key-2", "hash-2", {"ok": 2}, ttl_seconds=60)

    # Wall-clock expiry purges stale completed rows.
    real_time = time.time
    monkeypatch.setattr("rcag.transport.idempotency.time.time", lambda: real_time() + 120)
    assert store.acquire("key-2", "hash-2", ttl_seconds=60, max_entries=2) == ("acquired", None)
    store.abort("key-2")

    # Corrupt stored JSON is reported as a store error rather than escaping raw.
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT OR REPLACE INTO stage_idempotency(cache_key, request_hash, state, response_json, created_at, expires_at, last_used_at) "
            "VALUES ('broken', 'bh', 'completed', '{not-json', 0, 99999999999, 0)"
        )
    with pytest.raises(ComponentError, match="Stored idempotency response is invalid"):
        store.acquire("broken", "bh", ttl_seconds=60, max_entries=2)
    with pytest.raises(ComponentError, match="Idempotency store operation failed"):
        store._transaction(lambda _connection: (_ for _ in ()).throw(sqlite3.OperationalError("synthetic")))


def test_sqlite_idempotency_concurrent_pending_wait_then_replays(tmp_path):
    store_path = str(tmp_path / "concurrent.sqlite")
    first = SQLiteIdempotencyStore(store_path)
    second = SQLiteIdempotencyStore(store_path)
    assert first.acquire("shared", "hash", ttl_seconds=30, max_entries=4) == ("acquired", None)
    result = {}

    def waiter():
        result["value"] = second.acquire("shared", "hash", ttl_seconds=30, max_entries=4, wait_seconds=2.0)

    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.1)
    assert thread.is_alive()
    first.complete("shared", "hash", {"done": True}, ttl_seconds=30)
    thread.join(timeout=3)
    assert result["value"] == ("replay", {"done": True})


def test_handler_rejects_invalid_durable_configuration():
    catalog = standard_catalog()
    with pytest.raises(ConfigurationError, match="idempotency_db_path requires"):
        make_remote_stage_handler(catalog, stage_method_ids=["literal/value"], token_env=TOKEN_ENV,
                                  idempotency_db_path="ignored.sqlite", idempotency_cache_entries=0)
    for wait in (-1, 61, True, float("inf")):
        with pytest.raises(ConfigurationError, match="idempotency_wait_seconds"):
            make_remote_stage_handler(catalog, stage_method_ids=["literal/value"], token_env=TOKEN_ENV,
                                      idempotency_wait_seconds=wait)


def test_persistent_index_registry_cross_instance_resolution_revoke_and_expiry(tmp_path):
    path = str(tmp_path / "handles.sqlite")
    created = []

    def factory_a(**kwargs):
        accessor = Accessor(kwargs["generation"])
        accessor.factory_kwargs = kwargs
        created.append(accessor)
        return accessor

    registry_a = IndexRegistry(path, accessor_factory=factory_a)
    registry_b = IndexRegistry(path, accessor_factory=factory_a)
    registry_plain = IndexRegistry(path)
    handle = registry_a.register(owner="alice", backend="sqlite", generation="g1", close_on_revoke=True)
    assert isinstance(handle, IndexHandle)
    # The database stores only a digest, never the raw bearer-style handle token.
    with sqlite3.connect(path) as connection:
        stored = connection.execute("SELECT token_hash FROM index_handles").fetchall()
    assert stored == [(hashlib.sha256(handle.identifier.encode("utf-8")).hexdigest(),)]
    assert handle.identifier not in path

    resolved = registry_b.resolve(handle, owner="alice")
    assert resolved.retrieve("query") == ["query", "g1"]
    assert registry_b.resolve(handle, owner="alice") is resolved
    assert len(created) == 1
    assert created[0].factory_kwargs == {"owner": "alice", "backend": "sqlite", "generation": "g1"}
    with pytest.raises(ComponentError, match="missing, stale or inaccessible"):
        registry_b.resolve(handle, owner="bob")
    with pytest.raises(ComponentError, match="not available in this process"):
        registry_plain.resolve(handle, owner="alice")
    with pytest.raises(ComponentError, match="Invalid index handle or owner"):
        registry_b.resolve("not-a-handle", owner="alice")
    with pytest.raises(ComponentError, match="Invalid index handle or owner"):
        registry_b.revoke(handle, owner=123)

    # Revocation in one registry invalidates resolution in another and closes
    # owned local accessors in both processes' views.
    registry_b.revoke(handle, owner="alice")
    assert created[0].closed == 1
    with pytest.raises(ComponentError, match="missing, stale or inaccessible"):
        registry_a.resolve(handle, owner="alice")
    with pytest.raises(ComponentError, match="missing, stale or inaccessible"):
        registry_a.revoke(handle, owner="alice")

    # Expiring capabilities reject resolution after TTL and purge lazily.
    expiring = registry_a.register(owner="alice", backend="sqlite", generation="g2", ttl_seconds=0.05)
    assert registry_a.resolve(expiring, owner="alice").retrieve("q") == ["q", "g2"]
    time.sleep(0.08)
    with pytest.raises(ComponentError, match="missing, stale or inaccessible"):
        registry_a.resolve(expiring, owner="alice")

    # Same-process accessors registered directly still resolve and close once.
    direct = Accessor("g3")
    local_handle = registry_a.register(owner="alice", backend="sqlite", generation="g3",
                                       accessor=direct, close_on_revoke=True)
    assert registry_a.resolve(local_handle, owner="alice") is direct
    registry_a.close()
    assert direct.closed == 1
    registry_a.close()
    with pytest.raises(ComponentError, match="closed"):
        registry_a.resolve(local_handle, owner="alice")
    with pytest.raises(ComponentError, match="closed"):
        registry_a.register(owner="alice", backend="sqlite", generation="g4")
    # Closing registry_b releases its own local cached accessors but leaves just
    # the shared database rows untouched for other live processes.
    assert created[0].closed == 1
    registry_b.close()
    registry_plain.close()


def test_persistent_index_registry_validation_and_error_paths(tmp_path):
    path = str(tmp_path / "handles.sqlite")
    with pytest.raises(ConfigurationError, match="accessor_factory must be callable"):
        IndexRegistry(path, accessor_factory="not-callable")
    with pytest.raises(ConfigurationError, match="requires a persistent registry path"):
        IndexRegistry(accessor_factory=lambda **_: Accessor())
    with pytest.raises(ConfigurationError, match="non-empty path"):
        IndexRegistry("   ")
    directory = tmp_path / "directory"
    directory.mkdir()
    with pytest.raises(ComponentError, match="Unable to initialize persistent index registry"):
        IndexRegistry(str(directory))

    factory_calls = []

    def bad_factory(**kwargs):
        factory_calls.append(kwargs)
        return object()

    registry = IndexRegistry(path, accessor_factory=bad_factory)
    with pytest.raises(ConfigurationError, match="Index accessor is required"):
        IndexRegistry(path).register(owner="alice", backend="sqlite", generation="g1")
    with pytest.raises(ConfigurationError, match="Index owner"):
        registry.register(owner="", backend="sqlite", generation="g1")
    for accessor in (object(),):
        with pytest.raises(ConfigurationError, match="retrieve"):
            IndexRegistry().register(owner="alice", backend="sqlite", generation="g1", accessor=accessor)
    with pytest.raises(ConfigurationError, match="close_on_revoke"):
        IndexRegistry().register(owner="alice", backend="sqlite", generation="g1", accessor=Accessor(), close_on_revoke=1)
    with pytest.raises(ConfigurationError, match="ttl_seconds requires"):
        IndexRegistry().register(owner="alice", backend="sqlite", generation="g1", accessor=Accessor(), ttl_seconds=5)
    for ttl in (0, -1, True, float("nan")):
        with pytest.raises(ConfigurationError, match="ttl_seconds must be"):
            registry.register(owner="alice", backend="sqlite", generation="g1", ttl_seconds=ttl)
    handle = registry.register(owner="alice", backend="sqlite", generation="g1")
    with pytest.raises(ComponentError, match="accessor_factory returned an invalid"):
        registry.resolve(handle, owner="alice")
    assert len(factory_calls) == 1
    with pytest.raises(ComponentError, match="Persistent index registry operation failed"):
        registry._transaction(lambda _connection: (_ for _ in ()).throw(sqlite3.OperationalError("synthetic")))

    # Closing a registry with a failing owned accessor reports a stable error.
    broken = Accessor("broken")
    broken.close = lambda: (_ for _ in ()).throw(RuntimeError("close failed"))
    owned = IndexRegistry(path)
    owned.register(owner="alice", backend="sqlite", generation="broken", accessor=broken, close_on_revoke=True)
    with pytest.raises(ComponentError, match="Failed to close 1 registry-owned"):
        owned.close()


def test_in_memory_registry_close_is_idempotent_and_revokes(tmp_path):
    registry = IndexRegistry()
    accessor = Accessor()
    handle = registry.register(owner="o", backend="sqlite", generation="g", accessor=accessor, close_on_revoke=True)
    with registry as active:
        assert active is registry
        assert active.resolve(handle, owner="o") is accessor
    assert accessor.closed == 1
    registry.close()
    assert accessor.closed == 1
    with pytest.raises(ComponentError, match="missing, stale or inaccessible"):
        registry.resolve(handle, owner="o")
