"""Opt-in structured execution logging; deliberately excludes document and prompt content."""
from __future__ import annotations
import json
import os
import re
import threading
import time
from pathlib import Path

_ALLOWED = frozenset({"event", "trace_id", "execution_id", "user_id", "pipeline_id", "stage_id",
                      "method_id", "state", "duration_seconds", "attempts", "error_type", "blocked_by",
                      "source_port", "target_stage", "target_port", "contract_kind", "contract_version",
                      "transport", "payload_bytes", "checksum", "correlation_id"})


class ExecutionLogger:
    def __init__(self, path: str | Path | None = None, *, sink=None):
        if path is not None and sink is not None:
            raise ValueError("Choose one log sink")
        self.path = Path(path) if path is not None else None
        self.sink = sink
        self._lock = threading.RLock()

    @staticmethod
    def sanitize_event(event: dict) -> dict:
        """Keep only approved scalar event fields; never raw args, context or credentials."""
        record = {"timestamp_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}
        for key, value in event.items():
            if key in _ALLOWED and (value is None or isinstance(value, (str, int, float, bool)) or
                                    (key == "blocked_by" and isinstance(value, list) and all(isinstance(v, str) for v in value))):
                record[key] = value
        return record

    def _write_record(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
        with self._lock:
            if self.sink is not None:
                self.sink(dict(record))
            elif self.path is not None:
                # A process-local lock; cross-process collection requires a collector.
                # O_NOFOLLOW prevents an existing final-component symlink from
                # redirecting audit output outside the intended log file.
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                if self.path.is_symlink():
                    raise OSError("Refusing to write through a symbolic-link log path")
                flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                descriptor = os.open(self.path, flags, 0o600)
                try:
                    if os.name != "nt" and hasattr(os, "fchmod"):
                        os.fchmod(descriptor, 0o600)
                    with os.fdopen(descriptor, "a", encoding="utf-8") as file:
                        file.write(line + "\n")
                except BaseException:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass
                    raise

    def emit(self, **event):
        """Emit sanitized event fields only; never raw args, context, stack or credentials."""
        record = self.sanitize_event(event)
        self._write_record(record)
        return record


class NullExecutionLogger:
    """No-op logger used by source exports until monitoring is explicitly enabled."""
    def emit(self, **event):
        return None


class MultiFileExecutionLogger:
    """Opt-in fan-out to one central JSONL log and per-stage/per-method logs.

    Events are sanitized once and written with the same timestamp and trace IDs.
    Files are local append-only logs; cross-process aggregation and rotation still
    belong to the deployment's logging collector.
    """
    def __init__(self, central_path: str | Path = "rcag_execution.jsonl",
                 detail_root: str | Path = "rcag_logs"):
        self.central = ExecutionLogger(central_path)
        self.detail_root = Path(detail_root)
        self._loggers: dict[Path, ExecutionLogger] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _segment(value, fallback: str) -> str:
        if not isinstance(value, str) or not value.strip():
            value = fallback
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
        return (safe or fallback)[:96]

    def _detail_logger(self, category: str, identifier: str) -> ExecutionLogger:
        safe = self._segment(identifier, "unknown")
        directory = self.detail_root / category
        with self._lock:
            self.detail_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self.detail_root.is_symlink():
                raise OSError("Refusing to write through a symbolic-link log directory")
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            if directory.is_symlink():
                raise OSError("Refusing to write through a symbolic-link detail-log directory")
            path = directory / f"{safe}.jsonl"
            if path not in self._loggers:
                self._loggers[path] = ExecutionLogger(path)
            return self._loggers[path]

    def emit(self, **event):
        record = ExecutionLogger.sanitize_event(event)
        self.central._write_record(record)
        stage_id = event.get("stage_id")
        method_id = event.get("method_id")
        if isinstance(stage_id, str) and stage_id.strip():
            self._detail_logger("stages", stage_id)._write_record(record)
        if isinstance(method_id, str) and method_id.strip():
            self._detail_logger("algorithms", method_id)._write_record(record)
        return record


class InstrumentedMethod:
    """Transparent call wrapper for exported method objects, with shared trace IDs.

    It instruments ordinary public methods without changing their signatures,
    result types or algorithms. It does not intercept native C-level operations.
    """
    def __init__(self, instance, *, logger: ExecutionLogger, stage_id: str,
                 method_id: str, trace_id: str | None = None, user_id: str | None = None):
        import uuid
        self._instance = instance
        self._logger = logger
        self._stage_id = stage_id
        self._method_id = method_id
        self._trace_id = trace_id or uuid.uuid4().hex
        self._user_id = user_id

    def __getattr__(self, name):
        from functools import wraps
        operation = getattr(self._instance, name)
        if not callable(operation) or name.startswith('_'):
            return operation

        @wraps(operation)
        def monitored(*args, **kwargs):
            import time
            begun = time.perf_counter()
            fields = dict(trace_id=self._trace_id, execution_id=self._trace_id,
                          user_id=self._user_id, stage_id=self._stage_id,
                          method_id=self._method_id)
            self._logger.emit(event='stage_started', state='running', **fields)
            try:
                result = operation(*args, **kwargs)
            except BaseException as exc:
                self._logger.emit(event='stage_finished', state='failed',
                                  duration_seconds=time.perf_counter()-begun,
                                  error_type=type(exc).__name__, **fields)
                raise
            self._logger.emit(event='stage_finished', state='succeeded',
                              duration_seconds=time.perf_counter()-begun, **fields)
            return result
        return monitored

class RotatingExecutionLogger(ExecutionLogger):
    """Sanitized JSONL logger with bounded size and deterministic backup rotation.

    Rotation is process-local. Multiple independent processes should write to a
    centralized collector rather than sharing one file; the implementation uses
    a lock only within this process.
    """
    def __init__(self, path: str | Path, *, max_bytes: int = 10 * 1024 * 1024, backups: int = 5):
        if type(max_bytes) is not int or not 1024 <= max_bytes <= 2**31:
            raise ValueError("max_bytes must be between 1 KiB and 2 GiB")
        if type(backups) is not int or not 0 <= backups <= 100:
            raise ValueError("backups must be between 0 and 100")
        super().__init__(path)
        self.max_bytes, self.backups = max_bytes, backups

    def _write_record(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        encoded = line.encode("utf-8")
        if len(encoded) > self.max_bytes:
            raise ValueError("Sanitized log record exceeds max_bytes; record was not written")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self.path.is_symlink():
                raise OSError("Refusing to write through a symbolic-link log path")
            try:
                current_size = self.path.stat().st_size if self.path.exists() else 0
            except OSError:
                current_size = 0
            if current_size and current_size + len(encoded) > self.max_bytes:
                if self.backups:
                    oldest = self.path.with_name(self.path.name + f".{self.backups}")
                    oldest.unlink(missing_ok=True)
                    for index in range(self.backups - 1, 0, -1):
                        source = self.path.with_name(self.path.name + f".{index}")
                        if source.exists() and not source.is_symlink():
                            source.replace(self.path.with_name(self.path.name + f".{index + 1}"))
                    self.path.replace(self.path.with_name(self.path.name + ".1"))
                else:
                    self.path.unlink(missing_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            if hasattr(os, "O_NOFOLLOW"): flags |= os.O_NOFOLLOW
            fd = os.open(self.path, flags, 0o600)
            try:
                if os.name != "nt" and hasattr(os, "fchmod"): os.fchmod(fd, 0o600)
                with os.fdopen(fd, "ab") as stream: stream.write(encoded)
            except BaseException:
                try: os.close(fd)
                except OSError: pass
                raise
