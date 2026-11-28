"""Bounded stage-to-stage transfer with explicit transport modes.

Modes:
- in_process: pass trusted Python objects by reference (fastest, same process).
- json: serialize/de-serialize through the safe versioned allow-list.
- artifact: serialize to private, checksum-verified temporary artifacts.
- auto: JSON inline below a byte threshold, artifact above it.

This module is a local transport boundary, not a distributed broker. Artifact
references are scoped to one execution and are deleted when that execution ends.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import uuid
from typing import Any, Callable

from ..core import ComponentError, ConfigurationError
from ..contracts.dynamic import PortContract
from .codec import SafeJSONCodec

_ALLOWED_MODES = {"in_process", "json", "artifact", "auto"}
_EXECUTION_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_ARTIFACT_ID = re.compile(r"^[a-f0-9]{32}$")


@dataclass(frozen=True)
class ArtifactReference:
    artifact_id: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class TransferEnvelope:
    schema_version: int
    execution_id: str
    source_stage: str
    source_port: str
    contract_kind: str
    contract_version: str
    contract_fingerprint: str
    mode: str
    payload_bytes: int
    sha256: str | None = None
    inline_payload: bytes | None = field(default=None, repr=False, compare=False)
    artifact: ArtifactReference | None = None
    _in_process_value: Any = field(default=None, repr=False, compare=False)


def _contract_fingerprint(contract: PortContract) -> str:
    import json
    body = {"kind": contract.kind, "version": contract.version, "extension": contract.extension}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


class TransferManager:
    """Owns payload serialization, transport envelopes, integrity checks and cleanup."""

    def __init__(self, mode: str = "in_process", *, inline_threshold_bytes: int = 256 * 1024,
                 max_payload_bytes: int = 64 * 1024 * 1024,
                 artifact_root: str | Path | None = None,
                 observer: Callable[[dict[str, Any]], None] | None = None,
                 codec: SafeJSONCodec | None = None):
        if mode not in _ALLOWED_MODES:
            raise ConfigurationError(f"Unknown stage transport mode {mode!r}")
        for name, value in (("inline_threshold_bytes", inline_threshold_bytes),
                            ("max_payload_bytes", max_payload_bytes)):
            if type(value) is not int or value < 1:
                raise ConfigurationError(f"{name} must be a positive integer")
        if inline_threshold_bytes > max_payload_bytes:
            raise ConfigurationError("inline threshold cannot exceed maximum payload size")
        self.mode = mode
        self.inline_threshold_bytes = inline_threshold_bytes
        self.max_payload_bytes = max_payload_bytes
        self.observer = observer
        self.codec = codec or SafeJSONCodec()
        self._lock = threading.RLock()
        self._artifact_root = Path(artifact_root).expanduser() if artifact_root is not None else None
        self._session_dir: Path | None = None
        self._execution_id: str | None = None
        self._closed = False
        self.stats = {"mode": mode, "published": 0, "received": 0, "inline_bytes": 0,
                      "artifact_count": 0, "artifact_bytes": 0, "in_process_values": 0,
                      "serialization_seconds": 0.0}

    def begin_execution(self, execution_id: str) -> None:
        if not isinstance(execution_id, str) or not _EXECUTION_ID.fullmatch(execution_id):
            raise ConfigurationError("Invalid transfer execution ID")
        with self._lock:
            if self._closed:
                raise ComponentError("Transfer manager is closed")
            if self._execution_id is not None and self._execution_id != execution_id:
                raise ComponentError("Transfer manager cannot serve concurrent executions")
            if self._execution_id is None:
                self.stats = {"mode": self.mode, "published": 0, "received": 0, "inline_bytes": 0,
                              "artifact_count": 0, "artifact_bytes": 0, "in_process_values": 0,
                              "serialization_seconds": 0.0}
            self._execution_id = execution_id
            if self.mode in {"artifact", "auto"} and self._session_dir is None:
                if self._artifact_root is None:
                    self._session_dir = Path(tempfile.mkdtemp(prefix="rcag-transfer-"))
                else:
                    root = self._artifact_root
                    if root.is_symlink():
                        raise ConfigurationError("Transfer artifact root must not be a symbolic link")
                    root.mkdir(parents=True, exist_ok=True, mode=0o700)
                    if not root.is_dir() or root.is_symlink():
                        raise ConfigurationError("Transfer artifact root must be a regular directory")
                    root = root.resolve(strict=True)
                    self._session_dir = Path(tempfile.mkdtemp(prefix=f"{execution_id}-", dir=root))
                try:
                    os.chmod(self._session_dir, 0o700)
                except OSError:
                    # Windows ACLs do not map to POSIX mode bits; creation still uses
                    # a unique directory and callers must configure OS-level ACLs.
                    pass

    def _ensure_execution(self, execution_id: str) -> None:
        if self._execution_id is None:
            self.begin_execution(execution_id)
        elif self._execution_id != execution_id:
            raise ComponentError("Transfer envelope belongs to another execution")
        if self._closed:
            raise ComponentError("Transfer manager is closed")

    def publish(self, value: Any, *, execution_id: str, source_stage: str,
                source_port: str, contract: PortContract) -> TransferEnvelope:
        self._ensure_execution(execution_id)
        if not isinstance(contract, PortContract):
            raise ConfigurationError("Stage transfer requires a PortContract")
        start = time.perf_counter()
        fingerprint = _contract_fingerprint(contract)
        if self.mode == "in_process":
            envelope = TransferEnvelope(1, execution_id, source_stage, source_port,
                contract.kind, contract.version, fingerprint, "in_process", 0,
                _in_process_value=value)
            with self._lock:
                self.stats["published"] += 1
                self.stats["in_process_values"] += 1
        else:
            raw = self.codec.dumps(value)
            elapsed = time.perf_counter() - start
            if len(raw) > self.max_payload_bytes:
                raise ComponentError(f"Stage payload exceeds maximum transfer size ({len(raw)} > {self.max_payload_bytes})")
            digest = hashlib.sha256(raw).hexdigest()
            use_artifact = self.mode == "artifact" or (self.mode == "auto" and len(raw) > self.inline_threshold_bytes)
            if use_artifact:
                artifact = self._write_artifact(raw, digest)
                envelope = TransferEnvelope(1, execution_id, source_stage, source_port,
                    contract.kind, contract.version, fingerprint, "artifact", len(raw),
                    sha256=digest, artifact=artifact)
                with self._lock:
                    self.stats["artifact_count"] += 1
                    self.stats["artifact_bytes"] += len(raw)
            else:
                envelope = TransferEnvelope(1, execution_id, source_stage, source_port,
                    contract.kind, contract.version, fingerprint, "json", len(raw),
                    sha256=digest, inline_payload=raw)
                with self._lock:
                    self.stats["inline_bytes"] += len(raw)
            with self._lock:
                self.stats["published"] += 1
                self.stats["serialization_seconds"] += elapsed
        self._emit(event="transfer_published", execution_id=execution_id, stage_id=source_stage,
                   source_port=source_port, contract_kind=contract.kind,
                   contract_version=contract.version, transport=envelope.mode,
                   payload_bytes=envelope.payload_bytes, checksum=envelope.sha256)
        return envelope

    def receive(self, envelope: TransferEnvelope, *, execution_id: str,
                expected_contract: PortContract, target_stage: str, target_port: str,
                expected_source_stage: str | None = None,
                expected_source_port: str | None = None) -> Any:
        self._ensure_execution(execution_id)
        if not isinstance(envelope, TransferEnvelope) or envelope.schema_version != 1:
            raise ComponentError("Invalid or unsupported stage transfer envelope")
        if envelope.execution_id != execution_id:
            raise ComponentError("Stage transfer execution ID mismatch")
        if expected_source_stage is not None and envelope.source_stage != expected_source_stage:
            raise ComponentError("Stage transfer source stage mismatch")
        if expected_source_port is not None and envelope.source_port != expected_source_port:
            raise ComponentError("Stage transfer source port mismatch")
        if (envelope.contract_kind, envelope.contract_version, envelope.contract_fingerprint) != (
            expected_contract.kind, expected_contract.version, _contract_fingerprint(expected_contract)):
            raise ComponentError(f"Stage transfer contract mismatch at {target_stage}.{target_port}")
        if envelope.mode == "in_process":
            value = envelope._in_process_value
        elif envelope.mode == "json":
            raw = envelope.inline_payload
            if not isinstance(raw, bytes):
                raise ComponentError("Inline stage transfer payload is missing")
            value = self._decode_verified(raw, envelope)
        elif envelope.mode == "artifact":
            raw = self._read_artifact(envelope)
            value = self._decode_verified(raw, envelope)
        else:
            raise ComponentError("Unknown stage transfer mode in envelope")
        expected_contract.validate(value, stage=target_stage, port=target_port)
        with self._lock:
            self.stats["received"] += 1
        self._emit(event="transfer_received", execution_id=execution_id, stage_id=envelope.source_stage,
                   source_port=envelope.source_port, target_stage=target_stage, target_port=target_port,
                   contract_kind=expected_contract.kind, transport=envelope.mode,
                   payload_bytes=envelope.payload_bytes, checksum=envelope.sha256)
        return value

    def _decode_verified(self, raw: bytes, envelope: TransferEnvelope) -> Any:
        if len(raw) != envelope.payload_bytes:
            raise ComponentError("Stage transfer payload length mismatch")
        digest = hashlib.sha256(raw).hexdigest()
        if not envelope.sha256 or not __import__("hmac").compare_digest(digest, envelope.sha256):
            raise ComponentError("Stage transfer checksum mismatch")
        return self.codec.loads(raw)

    def _write_artifact(self, raw: bytes, digest: str) -> ArtifactReference:
        with self._lock:
            session = self._session_dir
        if session is None or session.is_symlink() or not session.is_dir():
            raise ComponentError("Stage transfer artifact session is unavailable")
        artifact_id = uuid.uuid4().hex
        target = session / f"{artifact_id}.json"
        temporary = session / f".{artifact_id}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(temporary, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except BaseException:
            try:
                temporary.unlink(missing_ok=True)
            finally:
                raise
        return ArtifactReference(artifact_id, len(raw), digest)

    def _read_artifact(self, envelope: TransferEnvelope) -> bytes:
        ref = envelope.artifact
        if ref is None or not _ARTIFACT_ID.fullmatch(ref.artifact_id):
            raise ComponentError("Invalid stage artifact reference")
        with self._lock:
            session = self._session_dir
        if session is None or session.is_symlink() or not session.is_dir():
            raise ComponentError("Stage artifact session is unavailable")
        path = session / f"{ref.artifact_id}.json"
        if path.is_symlink() or not path.is_file() or path.resolve().parent != session.resolve():
            raise ComponentError("Stage artifact is missing or unsafe")
        if ref.size_bytes != envelope.payload_bytes or ref.sha256 != envelope.sha256:
            raise ComponentError("Stage artifact reference metadata mismatch")
        if path.stat().st_size > self.max_payload_bytes:
            raise ComponentError("Stage artifact exceeds configured transfer limit")
        return path.read_bytes()

    def _emit(self, **event) -> None:
        if self.observer is not None:
            self.observer(event)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.stats)

    def close_execution(self) -> None:
        with self._lock:
            session, self._session_dir = self._session_dir, None
            self._execution_id = None
        if session is not None:
            if session.is_symlink():
                raise ComponentError("Refusing to clean a symbolic-link artifact session")
            shutil.rmtree(session, ignore_errors=False)

    def close(self) -> None:
        self.close_execution()
        with self._lock:
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
