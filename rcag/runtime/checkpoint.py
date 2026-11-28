"""Atomic JSON checkpoints that store references and execution metadata, not document bodies."""
from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from ..core import ConfigurationError

CHECKPOINT_SCHEMA_VERSION = 1

class CheckpointStore:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()

    def save(self, *, plan_fingerprint: str, run_id: str, stages: dict[str, dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(plan_fingerprint, str) or len(plan_fingerprint) != 64 or any(c not in "0123456789abcdef" for c in plan_fingerprint.lower()):
            raise ConfigurationError("Checkpoint plan_fingerprint must be a SHA-256 hex digest.")
        if not isinstance(run_id, str) or not run_id.strip() or not isinstance(stages, dict):
            raise ConfigurationError("Checkpoint requires a non-empty run_id and stage mapping.")
        safe_stages = {}
        for sid, data in stages.items():
            if not isinstance(sid, str) or not sid or not isinstance(data, dict):
                raise ConfigurationError("Checkpoint stage entries must map stage IDs to metadata mappings.")
            status = data.get("status")
            if status not in {"pending", "ready", "running", "succeeded", "failed", "retrying", "cancelled", "skipped"}:
                raise ConfigurationError(f"Checkpoint stage '{sid}' has an invalid status.")
            refs = data.get("artifact_refs", [])
            if not isinstance(refs, list) or not all(isinstance(x, str) and x for x in refs):
                raise ConfigurationError(f"Checkpoint stage '{sid}' artifact_refs must be a list of non-empty strings.")
            safe_stages[sid] = {"status": status, "component_version": str(data.get("component_version", "1")), "contract_version": str(data.get("contract_version", "1")), "artifact_refs": list(refs)}
        payload = {"checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION, "plan_fingerprint": plan_fingerprint, "run_id": run_id, "stages": safe_stages}
        encoded = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, self.path)
        finally:
            Path(temp_name).unlink(missing_ok=True)
        return payload

    def load(self, *, expected_plan_fingerprint: str, expected_versions: dict[str, tuple[str, str]] | None = None) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"Cannot read checkpoint ({type(exc).__name__}).") from exc
        if not isinstance(payload, dict) or payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ConfigurationError("Unsupported or malformed checkpoint schema.")
        if payload.get("plan_fingerprint") != expected_plan_fingerprint:
            raise ConfigurationError("Checkpoint plan fingerprint mismatch; resume is unsafe.")
        stages = payload.get("stages")
        if not isinstance(stages, dict):
            raise ConfigurationError("Checkpoint stage data is malformed.")
        for sid, versions in (expected_versions or {}).items():
            saved = stages.get(sid)
            if saved is None or (saved.get("component_version"), saved.get("contract_version")) != tuple(versions):
                raise ConfigurationError(f"Checkpoint stage '{sid}' version mismatch; resume is unsafe.")
        return payload
