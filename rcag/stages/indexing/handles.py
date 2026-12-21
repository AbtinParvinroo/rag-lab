"""Opaque, tenant-checked index capability handles for local stage orchestration.

Handles carry no filesystem paths or database credentials. The default
``IndexRegistry`` resolves handles in process memory. Passing ``path`` enables a
SQLite-backed registry whose handles survive restarts and can be resolved by
other processes that share the database path and a trusted ``accessor_factory``.
Persistent storage keeps only a SHA-256 digest of each handle token.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import secrets
import sqlite3
import threading
import time

from rcag.core import ComponentError, ConfigurationError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS index_handles (
    token_hash TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    backend TEXT NOT NULL,
    generation TEXT NOT NULL,
    close_on_revoke INTEGER NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL
);
CREATE INDEX IF NOT EXISTS idx_index_handles_expires ON index_handles(expires_at);
"""


def _token_hash(identifier: str) -> str:
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class IndexHandle:
    identifier: str
    backend: str
    generation: str


class IndexRegistry:
    """Tenant-checked registry with optional durable SQLite-backed handles."""

    def __init__(self, path: str | None = None, *, accessor_factory=None):
        self._lock = threading.RLock()
        self._path = None
        self._accessor_factory = accessor_factory
        self._closed = False
        if accessor_factory is not None and not callable(accessor_factory):
            raise ConfigurationError('accessor_factory must be callable')
        if path is None:
            if accessor_factory is not None:
                raise ConfigurationError('accessor_factory requires a persistent registry path')
            # Opaque ID -> (owner, backend, generation, trusted accessor, close_on_revoke)
            self._active = {}
            self._local = {}
            return
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ConfigurationError('Index registry path must be a non-empty path')
        self._path = str(Path(path).expanduser())
        self._active = {}
        # token hash -> {"accessor": object, "close_on_revoke": bool}
        self._local = {}
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        connection = None
        try:
            connection = self._connect()
            connection.executescript(_SCHEMA)
            connection.execute("PRAGMA journal_mode = WAL")
        except (OSError, sqlite3.Error) as exc:
            raise ComponentError(f'Unable to initialize persistent index registry: {type(exc).__name__}') from exc
        finally:
            if connection is not None:
                connection.close()

    def _connect(self):
        connection = sqlite3.connect(self._path, timeout=30.0, isolation_level=None)
        connection.execute("PRAGMA busy_timeout = 30000")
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
            raise ComponentError(f'Persistent index registry operation failed: {type(exc).__name__}') from exc
        finally:
            connection.close()

    def register(self, *, owner: str, backend: str, generation: str, accessor=None,
                 close_on_revoke: bool = False, ttl_seconds: float | None = None) -> IndexHandle:
        if not owner or not isinstance(owner, str) or not backend or not isinstance(backend, str) or not generation or not isinstance(generation, str):
            raise ConfigurationError('Index owner, backend and generation are required')
        if accessor is None:
            if self._path is None:
                raise ConfigurationError('Index accessor must provide retrieve(query)')
            if self._accessor_factory is None:
                raise ConfigurationError('Index accessor is required when no accessor_factory is configured')
        elif not callable(getattr(accessor, 'retrieve', None)):
            raise ConfigurationError('Index accessor must provide retrieve(query)')
        if type(close_on_revoke) is not bool:
            raise ConfigurationError('close_on_revoke must be a boolean')
        if ttl_seconds is not None:
            if self._path is None:
                raise ConfigurationError('ttl_seconds requires a persistent registry')
            if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
                raise ConfigurationError('ttl_seconds must be a positive number')
        handle = IndexHandle(secrets.token_hex(24), backend, generation)
        if self._path is None:
            with self._lock:
                self._active[handle.identifier] = (owner, backend, generation, accessor, close_on_revoke)
            return handle
        token_hash = _token_hash(handle.identifier)
        now = time.time()
        expires_at = now + ttl_seconds if ttl_seconds is not None else None

        def action(connection):
            connection.execute(
                "INSERT INTO index_handles(token_hash, owner, backend, generation, close_on_revoke, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (token_hash, owner, backend, generation, int(close_on_revoke), now, expires_at),
            )

        with self._lock:
            if self._closed:
                raise ComponentError('Index registry is closed')
            self._transaction(action)
            if accessor is not None:
                self._local[token_hash] = {"accessor": accessor, "close_on_revoke": close_on_revoke}
        return handle

    def _drop_local(self, token_hash: str):
        entry = self._local.pop(token_hash, None)
        if entry is None:
            return
        accessor, owned = entry["accessor"], entry["close_on_revoke"]
        # An accessor can intentionally be shared by multiple handles. Close
        # an owned accessor only after its final local handle is removed.
        still_referenced = any(item["accessor"] is accessor for item in self._local.values())
        if owned and not still_referenced:
            close = getattr(accessor, 'close', None)
            if callable(close):
                close()

    def resolve(self, handle: IndexHandle, *, owner: str):
        if not isinstance(handle, IndexHandle) or not isinstance(owner, str):
            raise ComponentError('Invalid index handle or owner')
        if self._path is None:
            with self._lock:
                value = self._active.get(handle.identifier)
                if value is None or value[:3] != (owner, handle.backend, handle.generation):
                    raise ComponentError('Index handle missing, stale or inaccessible')
                return value[3]
        token_hash = _token_hash(handle.identifier)
        with self._lock:
            if self._closed:
                raise ComponentError('Index registry is closed')
            now = time.time()

            def action(connection):
                connection.execute(
                    "DELETE FROM index_handles WHERE expires_at IS NOT NULL AND expires_at <= ?",
                    (now,),
                )
                row = connection.execute(
                    "SELECT owner, backend, generation, close_on_revoke, expires_at FROM index_handles WHERE token_hash = ?",
                    (token_hash,),
                ).fetchone()
                if row is None or row[:3] != (owner, handle.backend, handle.generation):
                    return None
                return row

            row = self._transaction(action)
            if row is None:
                self._drop_local(token_hash)
                raise ComponentError('Index handle missing, stale or inaccessible')
            entry = self._local.get(token_hash)
            if entry is not None:
                return entry["accessor"]
            if self._accessor_factory is None:
                raise ComponentError('Index accessor is not available in this process')
            accessor = self._accessor_factory(owner=owner, backend=handle.backend, generation=handle.generation)
            if not callable(getattr(accessor, 'retrieve', None)):
                raise ComponentError('accessor_factory returned an invalid accessor')
            self._local[token_hash] = {"accessor": accessor, "close_on_revoke": bool(row[3])}
            return accessor

    def revoke(self, handle: IndexHandle, *, owner: str):
        if not isinstance(handle, IndexHandle) or not isinstance(owner, str):
            raise ComponentError('Invalid index handle or owner')
        if self._path is None:
            with self._lock:
                value = self._active.get(handle.identifier)
                if value is None or value[:3] != (owner, handle.backend, handle.generation):
                    raise ComponentError('Index handle missing, stale or inaccessible')
                self._active.pop(handle.identifier, None)
                accessor, owned = value[3], value[4]
                # An accessor can intentionally be shared by multiple handles. Close
                # an owned accessor only after its final live handle is removed.
                still_referenced = any(item[3] is accessor for item in self._active.values())
            if owned and not still_referenced:
                close = getattr(accessor, 'close', None)
                if callable(close):
                    close()
            return
        token_hash = _token_hash(handle.identifier)
        with self._lock:
            if self._closed:
                raise ComponentError('Index registry is closed')

            def action(connection):
                row = connection.execute(
                    "SELECT owner, backend, generation FROM index_handles WHERE token_hash = ?",
                    (token_hash,),
                ).fetchone()
                if row is None or row != (owner, handle.backend, handle.generation):
                    return False
                connection.execute("DELETE FROM index_handles WHERE token_hash = ?", (token_hash,))
                return True

            if not self._transaction(action):
                raise ComponentError('Index handle missing, stale or inaccessible')
            self._drop_local(token_hash)

    def close(self):
        """Release local resources; in-memory handles are revoked.

        For a persistent registry, database rows remain so other processes can
        use the handles; call ``revoke`` to invalidate one. Local cached
        accessors registered with ``close_on_revoke=True`` are closed once.
        """
        with self._lock:
            entries = list(self._active.values()) if self._path is None else list(self._local.values())
            self._active.clear()
            self._local.clear()
            self._closed = True
        seen = set()
        errors = []
        for value in entries:
            if self._path is None:
                accessor, owned = value[3], value[4]
            else:
                accessor, owned = value["accessor"], value["close_on_revoke"]
            identity = id(accessor)
            if not owned or identity in seen:
                continue
            seen.add(identity)
            close = getattr(accessor, 'close', None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise ComponentError(
                f'Failed to close {len(errors)} registry-owned index accessor(s)'
            ) from errors[0]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
