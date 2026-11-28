"""Opaque, tenant-checked index capability handles for local stage orchestration.

Handles carry no filesystem paths or database credentials. Resolving a handle
requires the same trusted in-process registry and an exact owner ID. This is not
a distributed/cross-process handle store.
"""
from __future__ import annotations
from dataclasses import dataclass
import secrets
import threading
from rcag.core import ComponentError, ConfigurationError

@dataclass(frozen=True)
class IndexHandle:
    identifier: str
    backend: str
    generation: str

class IndexRegistry:
    def __init__(self):
        self._lock = threading.RLock()
        # opaque ID -> (owner, backend, generation, trusted accessor, close_on_revoke)
        self._active = {}

    def register(self, *, owner: str, backend: str, generation: str, accessor,
                 close_on_revoke: bool = False) -> IndexHandle:
        if not owner or not isinstance(owner, str) or not backend or not isinstance(backend, str) or not generation or not isinstance(generation, str):
            raise ConfigurationError('Index owner, backend and generation are required')
        if not callable(getattr(accessor, 'retrieve', None)):
            raise ConfigurationError('Index accessor must provide retrieve(query)')
        if type(close_on_revoke) is not bool:
            raise ConfigurationError('close_on_revoke must be a boolean')
        handle = IndexHandle(secrets.token_hex(24), backend, generation)
        with self._lock:
            self._active[handle.identifier] = (owner, backend, generation, accessor, close_on_revoke)
        return handle

    def resolve(self, handle: IndexHandle, *, owner: str):
        if not isinstance(handle, IndexHandle) or not isinstance(owner, str):
            raise ComponentError('Invalid index handle or owner')
        with self._lock:
            value = self._active.get(handle.identifier)
            if value is None or value[:3] != (owner, handle.backend, handle.generation):
                raise ComponentError('Index handle missing, stale or inaccessible')
            return value[3]

    def revoke(self, handle: IndexHandle, *, owner: str):
        if not isinstance(handle, IndexHandle) or not isinstance(owner, str):
            raise ComponentError('Invalid index handle or owner')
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

    def close(self):
        """Revoke every handle and close registry-owned accessors exactly once.

        Accessors are externally owned by default. Only accessors explicitly
        registered with ``close_on_revoke=True`` are closed here.
        """
        with self._lock:
            entries = list(self._active.values())
            self._active.clear()
        seen = set()
        errors = []
        for value in entries:
            accessor, owned = value[3], value[4]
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
