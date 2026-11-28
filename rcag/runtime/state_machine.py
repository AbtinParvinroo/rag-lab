"""Explicit, testable runtime state transitions for pipeline stages."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any
from ..core import ConfigurationError

STAGE_STATES = frozenset({"pending", "ready", "running", "succeeded", "failed", "retrying", "cancelled", "skipped"})
_ALLOWED = {
    "pending": {"ready", "cancelled", "skipped"},
    "ready": {"running", "cancelled", "skipped"},
    "running": {"succeeded", "failed", "retrying", "cancelled"},
    "retrying": {"running", "failed", "cancelled"},
    "succeeded": set(), "failed": set(), "cancelled": set(), "skipped": set(),
}

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

@dataclass(frozen=True)
class StateEvent:
    stage_id: str
    previous: str
    current: str
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)

class StageStateMachine:
    def __init__(self, stage_ids):
        ids = tuple(stage_ids)
        if not ids or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise ConfigurationError("State machine requires unique, non-empty stage IDs.")
        self._states = {sid: "pending" for sid in ids}
        self._events: list[StateEvent] = []
        self._lock = RLock()

    def transition(self, stage_id: str, new_state: str, *, metadata: dict[str, Any] | None = None) -> StateEvent:
        if new_state not in STAGE_STATES:
            raise ConfigurationError(f"Unknown stage state '{new_state}'.")
        if metadata is not None and not isinstance(metadata, dict):
            raise ConfigurationError("State transition metadata must be a mapping.")
        with self._lock:
            if stage_id not in self._states:
                raise ConfigurationError(f"Unknown stage ID '{stage_id}'.")
            old = self._states[stage_id]
            if new_state not in _ALLOWED[old]:
                raise ConfigurationError(f"Invalid stage state transition for '{stage_id}': {old} -> {new_state}.")
            event = StateEvent(stage_id, old, new_state, _now(), dict(metadata or {}))
            self._states[stage_id] = new_state
            self._events.append(event)
            return event

    def state(self, stage_id: str) -> str:
        with self._lock:
            try:
                return self._states[stage_id]
            except KeyError as exc:
                raise ConfigurationError(f"Unknown stage ID '{stage_id}'.") from exc

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"states": dict(self._states), "events": [
                {"stage_id": e.stage_id, "previous": e.previous, "current": e.current,
                 "timestamp": e.timestamp, "metadata": dict(e.metadata)} for e in self._events
            ]}
