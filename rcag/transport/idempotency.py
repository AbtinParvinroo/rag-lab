"""Durable SQLite-backed idempotency store for remote Stage endpoints.

The store is safe to share between threads and processes on the same host that
open the same database path. Every operation uses a short-lived SQLite
connection and a write transaction, so a process crash never leaves an open
handle behind.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path

from ..core import ComponentError, ConfigurationError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stage_idempotency (
    cache_key TEXT PRIMARY KEY,
    request_hash TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('pending', 'completed')),
    response_json TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    last_used_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stage_idempotency_expires ON stage_idempotency(expires_at);
CREATE INDEX IF NOT EXISTS idx_stage_idempotency_used ON stage_idempotency(last_used_at);
"""


class SQLiteIdempotencyStore:
    """Persistent, bounded idempotency entries with wall-clock TTL and leases."""

    def __init__(self, path: str, *, timeout_seconds: float = 5.0, poll_interval_seconds: float = 0.05):
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ConfigurationError("idempotency database path must be a non-empty path")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ConfigurationError("idempotency store timeout must be positive")
        if isinstance(poll_interval_seconds, bool) or not isinstance(poll_interval_seconds, (int, float)) or not math.isfinite(poll_interval_seconds) or not 0 < poll_interval_seconds <= 5:
            raise ConfigurationError("idempotency store poll interval must be in (0, 5]")
        self.path = str(Path(path).expanduser())
        self._timeout_seconds = float(timeout_seconds)
        self._poll_interval_seconds = float(poll_interval_seconds)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        connection = None
        try:
            connection = self._connect()
            connection.executescript(_SCHEMA)
            connection.execute("PRAGMA journal_mode = WAL")
        except (OSError, sqlite3.Error) as exc:
            raise ComponentError(f"Unable to initialize idempotency store: {type(exc).__name__}") from exc
        finally:
            if connection is not None:
                connection.close()

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=self._timeout_seconds, isolation_level=None)
        connection.execute(f"PRAGMA busy_timeout = {int(self._timeout_seconds * 1000)}")
        return connection

    def _transaction(self, action):
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                result = action(connection)
            except BaseException:
                try:
                    connection.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            connection.execute("COMMIT")
            return result
        except sqlite3.Error as exc:
            raise ComponentError(f"Idempotency store operation failed: {type(exc).__name__}") from exc
        finally:
            connection.close()

    def _acquire_once(self, cache_key: str, request_hash: str, ttl_seconds: int, max_entries: int):
        now = time.time()

        def action(connection):
            connection.execute("DELETE FROM stage_idempotency WHERE expires_at <= ?", (now,))
            row = connection.execute(
                "SELECT request_hash, state, response_json FROM stage_idempotency WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is not None:
                stored_hash, state, response_json = row
                if stored_hash != request_hash:
                    return "conflict", None
                if state == "completed":
                    connection.execute(
                        "UPDATE stage_idempotency SET last_used_at = ? WHERE cache_key = ?",
                        (now, cache_key),
                    )
                    try:
                        return "replay", json.loads(response_json)
                    except (TypeError, json.JSONDecodeError) as exc:
                        raise ComponentError("Stored idempotency response is invalid") from exc
                return "busy", None
            count = connection.execute("SELECT COUNT(*) FROM stage_idempotency").fetchone()[0]
            if count >= max_entries:
                remove = count - max_entries + 1
                connection.execute(
                    "DELETE FROM stage_idempotency WHERE cache_key IN ("
                    "SELECT cache_key FROM stage_idempotency WHERE state = 'completed' "
                    "ORDER BY last_used_at ASC LIMIT ?)",
                    (remove,),
                )
                remaining = connection.execute("SELECT COUNT(*) FROM stage_idempotency").fetchone()[0]
                if remaining >= max_entries:
                    return "capacity", None
            connection.execute(
                "INSERT INTO stage_idempotency(cache_key, request_hash, state, response_json, created_at, expires_at, last_used_at) "
                "VALUES (?, ?, 'pending', NULL, ?, ?, ?)",
                (cache_key, request_hash, now, now + ttl_seconds, now),
            )
            return "acquired", None

        return self._transaction(action)

    def acquire(self, cache_key: str, request_hash: str, *, ttl_seconds: int, max_entries: int,
                wait_seconds: float = 5.0):
        """Reserve, replay, or classify an idempotency key.

        Returns ``(status, response)`` where status is ``acquired``, ``replay``,
        ``conflict``, ``busy``, or ``capacity``. While another execution holds a
        pending lease for the same key, this call polls until ``wait_seconds``.
        """
        if not isinstance(cache_key, str) or not cache_key or not isinstance(request_hash, str) or not request_hash:
            raise ConfigurationError("Idempotency keys and request hashes must be non-empty strings")
        if type(ttl_seconds) is not int or ttl_seconds < 1 or type(max_entries) is not int or max_entries < 1:
            raise ConfigurationError("Idempotency TTL and entry limit must be positive integers")
        if isinstance(wait_seconds, bool) or not isinstance(wait_seconds, (int, float)) or not math.isfinite(wait_seconds) or wait_seconds < 0:
            raise ConfigurationError("Idempotency wait must be a non-negative number")
        deadline = time.monotonic() + float(wait_seconds)
        while True:
            status, value = self._acquire_once(cache_key, request_hash, ttl_seconds, max_entries)
            if status != "busy":
                return status, value
            if time.monotonic() >= deadline:
                return "busy", None
            time.sleep(self._poll_interval_seconds)

    def complete(self, cache_key: str, request_hash: str, response: dict, *, ttl_seconds: int):
        if not isinstance(cache_key, str) or not cache_key or not isinstance(request_hash, str) or not request_hash:
            raise ConfigurationError("Idempotency keys and request hashes must be non-empty strings")
        if type(ttl_seconds) is not int or ttl_seconds < 1:
            raise ConfigurationError("Idempotency TTL must be a positive integer")
        try:
            encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ComponentError("Idempotency response is not JSON serializable") from exc
        now = time.time()

        def action(connection):
            updated = connection.execute(
                "UPDATE stage_idempotency SET state = 'completed', response_json = ?, expires_at = ?, last_used_at = ? "
                "WHERE cache_key = ? AND request_hash = ?",
                (encoded, now + ttl_seconds, now, cache_key, request_hash),
            ).rowcount
            if updated == 0:
                connection.execute(
                    "INSERT INTO stage_idempotency(cache_key, request_hash, state, response_json, created_at, expires_at, last_used_at) "
                    "VALUES (?, ?, 'completed', ?, ?, ?, ?)",
                    (cache_key, request_hash, encoded, now, now + ttl_seconds, now),
                )

        self._transaction(action)

    def abort(self, cache_key: str):
        """Release a pending reservation after a failed stage execution."""
        if not isinstance(cache_key, str) or not cache_key:
            raise ConfigurationError("Idempotency cache key must be a non-empty string")

        def action(connection):
            connection.execute(
                "DELETE FROM stage_idempotency WHERE cache_key = ? AND state = 'pending'",
                (cache_key,),
            )

        self._transaction(action)
