"""Durable SQLite job state, cancellation, idempotency and dead-letter support.

This is a local durable control-plane primitive, not a claim of distributed
exactly-once execution. Handlers must still make external side effects idempotent.
SQLite transactions protect state transitions across processes sharing the same
local database; use a production database for multi-host deployments.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..core import ConfigurationError, ComponentError

STATUSES = frozenset({"queued", "running", "retrying", "succeeded", "failed", "cancelled", "dead_letter"})
TERMINAL = frozenset({"succeeded", "failed", "cancelled", "dead_letter"})

@dataclass(frozen=True)
class JobRecord:
    job_id: str
    status: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int
    created_at: float
    updated_at: float
    available_at: float
    result: Any = None
    error_type: str | None = None
    idempotency_key: str | None = None
    cancel_requested: bool = False

class SQLiteJobStore:
    """SQLite-backed job ledger with atomic claims and explicit state transitions."""
    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 5000):
        self.path = str(path)
        if type(busy_timeout_ms) is not int or not 1 <= busy_timeout_ms <= 120_000:
            raise ConfigurationError("busy_timeout_ms must be between 1 and 120000")
        if self.path != ":memory:":
            p = Path(self.path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.path = str(p)
        self.busy_timeout_ms = busy_timeout_ms
        self._initialize()

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=self.busy_timeout_ms / 1000, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        db.execute("PRAGMA foreign_keys=ON")
        if self.path != ":memory:":
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
        return db

    @contextmanager
    def _db(self):
        db = self._connect()
        try:
            yield db
        finally:
            db.close()

    def _initialize(self):
        with self._db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS rcag_jobs (
              job_id TEXT PRIMARY KEY, status TEXT NOT NULL, payload_json TEXT NOT NULL,
              attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL,
              created_at REAL NOT NULL, updated_at REAL NOT NULL, available_at REAL NOT NULL,
              result_json TEXT, error_type TEXT, idempotency_key TEXT UNIQUE,
              cancel_requested INTEGER NOT NULL DEFAULT 0, payload_sha256 TEXT NOT NULL, lease_expires_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_rcag_jobs_ready ON rcag_jobs(status, available_at, created_at);
            CREATE TABLE IF NOT EXISTS rcag_job_events (
              event_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
              from_status TEXT, to_status TEXT NOT NULL, at REAL NOT NULL,
              error_type TEXT, detail_json TEXT NOT NULL DEFAULT '{}',
              FOREIGN KEY(job_id) REFERENCES rcag_jobs(job_id)
            );
            CREATE TABLE IF NOT EXISTS rcag_idempotency (
              idempotency_key TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL,
              job_id TEXT NOT NULL UNIQUE, created_at REAL NOT NULL,
              FOREIGN KEY(job_id) REFERENCES rcag_jobs(job_id)
            );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(rcag_jobs)")}
            if "lease_expires_at" not in columns:
                db.execute("ALTER TABLE rcag_jobs ADD COLUMN lease_expires_at REAL")

    @staticmethod
    def _json(value, label):
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"{label} must be finite JSON-compatible data") from exc

    @staticmethod
    def _record(row):
        return JobRecord(job_id=row["job_id"], status=row["status"], payload=json.loads(row["payload_json"]),
            attempts=row["attempts"], max_attempts=row["max_attempts"], created_at=row["created_at"],
            updated_at=row["updated_at"], available_at=row["available_at"],
            result=json.loads(row["result_json"]) if row["result_json"] is not None else None,
            error_type=row["error_type"], idempotency_key=row["idempotency_key"],
            cancel_requested=bool(row["cancel_requested"]))

    def submit(self, payload: Mapping[str, Any], *, job_id: str | None = None,
               idempotency_key: str | None = None, max_attempts: int = 3,
               available_at: float | None = None) -> JobRecord:
        if not isinstance(payload, Mapping):
            raise ConfigurationError("payload must be a mapping")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 100:
            raise ConfigurationError("max_attempts must be between 1 and 100")
        if idempotency_key is not None and (not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 256):
            raise ConfigurationError("idempotency_key must be a non-empty string of at most 256 characters")
        encoded = self._json(dict(payload), "payload")
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        now = time.time()
        jid = job_id or uuid.uuid4().hex
        if not isinstance(jid, str) or not jid or len(jid) > 200:
            raise ConfigurationError("job_id must be a non-empty string of at most 200 characters")
        available = now if available_at is None else float(available_at)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                if idempotency_key:
                    existing = db.execute("SELECT j.*, i.payload_sha256 AS idem_hash FROM rcag_idempotency i JOIN rcag_jobs j ON j.job_id=i.job_id WHERE i.idempotency_key=?", (idempotency_key,)).fetchone()
                    if existing:
                        if existing["idem_hash"] != digest:
                            raise ConfigurationError("idempotency_key was already used with a different payload")
                        db.commit(); return self._record(existing)
                db.execute("INSERT INTO rcag_jobs(job_id,status,payload_json,attempts,max_attempts,created_at,updated_at,available_at,idempotency_key,payload_sha256) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (jid,"queued",encoded,0,max_attempts,now,now,available,idempotency_key,digest))
                if idempotency_key:
                    db.execute("INSERT INTO rcag_idempotency VALUES(?,?,?,?)", (idempotency_key,digest,jid,now))
                db.execute("INSERT INTO rcag_job_events(job_id,from_status,to_status,at) VALUES(?,?,?,?)", (jid,None,"queued",now))
                row = db.execute("SELECT * FROM rcag_jobs WHERE job_id=?", (jid,)).fetchone()
                db.commit(); return self._record(row)
            except Exception:
                db.rollback(); raise

    def get(self, job_id: str) -> JobRecord | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM rcag_jobs WHERE job_id=?", (job_id,)).fetchone()
            return self._record(row) if row else None

    def claim(self, *, now: float | None = None, lease_seconds: float = 300.0) -> JobRecord | None:
        now = time.time() if now is None else float(now)
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int,float)) or not 1 <= lease_seconds <= 86400:
            raise ConfigurationError("lease_seconds must be between 1 and 86400")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM rcag_jobs WHERE status IN ('queued','retrying') AND available_at<=? AND cancel_requested=0 ORDER BY available_at,created_at LIMIT 1", (now,)).fetchone()
            if not row:
                db.commit(); return None
            db.execute("UPDATE rcag_jobs SET status='running',attempts=attempts+1,updated_at=?,lease_expires_at=? WHERE job_id=? AND status IN ('queued','retrying')", (now,now+float(lease_seconds),row["job_id"]))
            db.execute("INSERT INTO rcag_job_events(job_id,from_status,to_status,at) VALUES(?,?,?,?)", (row["job_id"],row["status"],"running",now))
            updated = db.execute("SELECT * FROM rcag_jobs WHERE job_id=?", (row["job_id"],)).fetchone()
            db.commit(); return self._record(updated)

    def complete(self, job_id: str, result: Any = None) -> JobRecord:
        result_json = self._json(result, "result")
        return self._transition(job_id, "succeeded", result_json=result_json, error_type=None)

    def fail(self, job_id: str, *, error_type: str, retry_delay: float = 0.0) -> JobRecord:
        if not isinstance(error_type, str) or not error_type or len(error_type) > 128:
            raise ConfigurationError("error_type must be a non-empty class/code name")
        if isinstance(retry_delay, bool) or not isinstance(retry_delay, (int,float)) or retry_delay < 0 or retry_delay > 86400:
            raise ConfigurationError("retry_delay must be between 0 and 86400 seconds")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM rcag_jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row: db.rollback(); raise ConfigurationError("Unknown job_id")
            if row["status"] != "running": db.rollback(); raise ConfigurationError("Only running jobs can fail")
            now=time.time(); status = "cancelled" if row["cancel_requested"] else ("dead_letter" if row["attempts"] >= row["max_attempts"] else "retrying")
            db.execute("UPDATE rcag_jobs SET status=?,updated_at=?,available_at=?,error_type=?,lease_expires_at=NULL WHERE job_id=?", (status,now,now+float(retry_delay),error_type,job_id))
            db.execute("INSERT INTO rcag_job_events(job_id,from_status,to_status,at,error_type) VALUES(?,?,?,?,?)", (job_id,"running",status,now,error_type))
            updated=db.execute("SELECT * FROM rcag_jobs WHERE job_id=?",(job_id,)).fetchone(); db.commit(); return self._record(updated)

    def cancel(self, job_id: str) -> JobRecord:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM rcag_jobs WHERE job_id=?",(job_id,)).fetchone()
            if not row: db.rollback(); raise ConfigurationError("Unknown job_id")
            if row["status"] in TERMINAL: db.commit(); return self._record(row)
            now=time.time(); status="cancelled" if row["status"] in {"queued","retrying"} else "running"
            db.execute("UPDATE rcag_jobs SET status=?,cancel_requested=1,updated_at=? WHERE job_id=?",(status,now,job_id))
            db.execute("INSERT INTO rcag_job_events(job_id,from_status,to_status,at) VALUES(?,?,?,?)",(job_id,row["status"],status,now))
            updated=db.execute("SELECT * FROM rcag_jobs WHERE job_id=?",(job_id,)).fetchone(); db.commit(); return self._record(updated)

    def renew_lease(self, job_id: str, *, lease_seconds: float = 300.0) -> bool:
        """Extend a running job lease; return False if it is no longer running."""
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int,float)) or not 1 <= lease_seconds <= 86400:
            raise ConfigurationError("lease_seconds must be between 1 and 86400")
        now = time.time()
        with self._db() as db:
            cursor = db.execute("UPDATE rcag_jobs SET lease_expires_at=?,updated_at=? WHERE job_id=? AND status='running'", (now+float(lease_seconds),now,job_id))
            return cursor.rowcount == 1

    def is_cancel_requested(self, job_id: str) -> bool:
        with self._db() as db:
            row=db.execute("SELECT cancel_requested FROM rcag_jobs WHERE job_id=?",(job_id,)).fetchone()
            if not row: raise ConfigurationError("Unknown job_id")
            return bool(row[0])

    def recover_expired(self, *, now: float | None = None) -> tuple[JobRecord, ...]:
        """Recover jobs whose worker lease expired after a crash or lost worker."""
        now = time.time() if now is None else float(now)
        recovered = []
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT * FROM rcag_jobs WHERE status='running' AND lease_expires_at IS NOT NULL AND lease_expires_at<=?", (now,)).fetchall()
            for row in rows:
                status = "cancelled" if row["cancel_requested"] else ("dead_letter" if row["attempts"] >= row["max_attempts"] else "retrying")
                db.execute("UPDATE rcag_jobs SET status=?,updated_at=?,available_at=?,lease_expires_at=NULL,error_type='WorkerLeaseExpired' WHERE job_id=?", (status,now,now,row["job_id"]))
                db.execute("INSERT INTO rcag_job_events(job_id,from_status,to_status,at,error_type) VALUES(?,?,?,?,?)", (row["job_id"],"running",status,now,"WorkerLeaseExpired"))
                updated = db.execute("SELECT * FROM rcag_jobs WHERE job_id=?", (row["job_id"],)).fetchone()
                recovered.append(self._record(updated))
            db.commit()
        return tuple(recovered)

    def dead_letters(self, *, limit: int = 100) -> tuple[JobRecord, ...]:
        if type(limit) is not int or not 1 <= limit <= 10000: raise ConfigurationError("limit must be 1..10000")
        with self._db() as db:
            rows=db.execute("SELECT * FROM rcag_jobs WHERE status='dead_letter' ORDER BY updated_at DESC LIMIT ?",(limit,)).fetchall()
            return tuple(self._record(row) for row in rows)

    def events(self, job_id: str) -> tuple[dict[str, Any], ...]:
        with self._db() as db:
            rows=db.execute("SELECT from_status,to_status,at,error_type,detail_json FROM rcag_job_events WHERE job_id=? ORDER BY event_id",(job_id,)).fetchall()
            return tuple(dict(row) | {"detail":json.loads(row["detail_json"])} for row in rows)

    def _transition(self, job_id, status, *, result_json=None, error_type=None):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM rcag_jobs WHERE job_id=?",(job_id,)).fetchone()
            if not row: db.rollback(); raise ConfigurationError("Unknown job_id")
            if row["status"] != "running": db.rollback(); raise ConfigurationError("Only running jobs can complete")
            now=time.time()
            if row["cancel_requested"]: status="cancelled"
            db.execute("UPDATE rcag_jobs SET status=?,updated_at=?,result_json=?,error_type=?,lease_expires_at=NULL WHERE job_id=?",(status,now,result_json,error_type,job_id))
            db.execute("INSERT INTO rcag_job_events(job_id,from_status,to_status,at,error_type) VALUES(?,?,?,?,?)",(job_id,"running",status,now,error_type))
            updated=db.execute("SELECT * FROM rcag_jobs WHERE job_id=?",(job_id,)).fetchone(); db.commit(); return self._record(updated)

class DurableJobWorker:
    """Execute one SQLite-ledger job with bounded retries and cancellation checks.

    The handler receives ``(payload, context)`` where context exposes ``cancelled``.
    Cancellation is cooperative: a running handler must check it between units of
    work. Retry delay uses capped exponential backoff and error types only are saved.
    """
    def __init__(self, store: SQLiteJobStore, handler, *, base_retry_delay: float = 1.0,
                 max_retry_delay: float = 60.0, logger=None):
        if not isinstance(store, SQLiteJobStore) or not callable(handler):
            raise ConfigurationError("DurableJobWorker requires SQLiteJobStore and a callable handler")
        if any(isinstance(x,bool) or not isinstance(x,(int,float)) or x < 0 for x in (base_retry_delay,max_retry_delay)) or max_retry_delay < base_retry_delay:
            raise ConfigurationError("Retry delays must be non-negative and max_retry_delay >= base_retry_delay")
        self.store, self.handler = store, handler
        self.base_retry_delay, self.max_retry_delay, self.logger = float(base_retry_delay), float(max_retry_delay), logger

    def run_once(self, *, now=None):
        job = self.store.claim(now=now)
        if job is None: return None
        worker = self
        class Context:
            job_id = job.job_id
            attempt = job.attempts
            @property
            def cancelled(self): return worker.store.is_cancel_requested(job.job_id)
            def raise_if_cancelled(self):
                if self.cancelled: raise JobCancelled("Job cancellation requested")
            def heartbeat(self, lease_seconds=300.0):
                return worker.store.renew_lease(job.job_id, lease_seconds=lease_seconds)
        try:
            if self.store.is_cancel_requested(job.job_id):
                return self.store.complete(job.job_id, {"status":"cancelled"})
            result = self.handler(job.payload, Context())
            completed = self.store.complete(job.job_id, result)
            if self.logger: self.logger.emit(event="job_finished", execution_id=job.job_id, state=completed.status, attempts=completed.attempts)
            return completed
        except JobCancelled:
            # complete() observes cancel_requested and transitions to cancelled.
            return self.store.complete(job.job_id, {"status":"cancelled"})
        except Exception as exc:
            delay = min(self.max_retry_delay, self.base_retry_delay * (2 ** max(0, job.attempts - 1)))
            failed = self.store.fail(job.job_id, error_type=type(exc).__name__, retry_delay=delay)
            if self.logger: self.logger.emit(event="job_finished", execution_id=job.job_id, state=failed.status, attempts=failed.attempts, error_type=failed.error_type)
            return failed

class JobCancelled(Exception):
    """Raised by a cooperative handler when its job was cancelled."""
