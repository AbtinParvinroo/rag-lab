from __future__ import annotations
import threading
import pytest
from rcag.execution.job_store import SQLiteJobStore, DurableJobWorker, JobCancelled
from rcag.core import ConfigurationError
from rcag.observability_metrics import MetricsRegistry, trace_context, current_trace_id, measure


def test_sqlite_job_store_persists_state_and_idempotent_submit(tmp_path):
    path = tmp_path / "jobs.sqlite3"
    store = SQLiteJobStore(path)
    first = store.submit({"q":"hello"}, idempotency_key="request-1")
    same = store.submit({"q":"hello"}, idempotency_key="request-1")
    assert first.job_id == same.job_id
    with pytest.raises(ConfigurationError):
        store.submit({"q":"different"}, idempotency_key="request-1")
    claimed = store.claim()
    assert claimed.status == "running" and claimed.attempts == 1
    assert store.complete(claimed.job_id, {"answer":"ok"}).status == "succeeded"
    assert SQLiteJobStore(path).get(first.job_id).result == {"answer":"ok"}
    assert [event["to_status"] for event in store.events(first.job_id)] == ["queued", "running", "succeeded"]


def test_job_retries_then_dead_letters_after_budget(tmp_path):
    store = SQLiteJobStore(tmp_path / "jobs.sqlite3")
    job = store.submit({"x":1}, max_attempts=2)
    worker = DurableJobWorker(store, lambda payload, ctx: (_ for _ in ()).throw(RuntimeError("private message must not persist")), base_retry_delay=0)
    assert worker.run_once().status == "retrying"
    assert worker.run_once().status == "dead_letter"
    dead = store.dead_letters()
    assert len(dead) == 1 and dead[0].job_id == job.job_id
    assert dead[0].error_type == "RuntimeError"
    assert "private message" not in str(dead[0])


def test_job_cancellation_is_cooperative_and_terminal(tmp_path):
    store = SQLiteJobStore(tmp_path / "jobs.sqlite3")
    job = store.submit({"x":1})
    store.cancel(job.job_id)
    assert store.get(job.job_id).status == "cancelled"
    assert store.claim() is None


def test_job_worker_cooperative_cancellation_during_handler(tmp_path):
    store = SQLiteJobStore(tmp_path / "jobs.sqlite3")
    job = store.submit({"x":1})
    entered = threading.Event()
    proceed = threading.Event()
    def handler(payload, context):
        entered.set(); proceed.wait(2); context.raise_if_cancelled(); return {"ok":True}
    worker = DurableJobWorker(store, handler)
    result_holder = []
    thread = threading.Thread(target=lambda: result_holder.append(worker.run_once()))
    thread.start(); assert entered.wait(2)
    store.cancel(job.job_id); proceed.set(); thread.join(3)
    assert not thread.is_alive()
    assert store.get(job.job_id).status == "cancelled"


def test_metrics_labels_are_bounded_and_prometheus_rendered():
    metrics = MetricsRegistry()
    metrics.inc("jobs", status="succeeded", user_email="secret@example.com")
    metrics.observe("duration_seconds", 0.2, stage="retrieve")
    output = metrics.render_prometheus()
    assert 'rcag_jobs_total{status="succeeded"} 1.0' in output
    assert "secret@example.com" not in output
    assert "rcag_duration_seconds_bucket" in output


def test_trace_context_resets_and_measure_records_failure():
    metrics = MetricsRegistry()
    assert current_trace_id() is None
    with trace_context("trace-test"):
        assert current_trace_id() == "trace-test"
        with pytest.raises(ValueError):
            with measure(metrics, "retrieval", stage="retrieve"):
                raise ValueError("x")
    assert current_trace_id() is None
    assert 'status="failed"' in metrics.render_prometheus()


def test_non_finite_metrics_rejected():
    metrics = MetricsRegistry()
    with pytest.raises(ValueError): metrics.observe("latency", float("nan"))
    with pytest.raises(ValueError): metrics.inc("requests", float("inf"))


def test_metrics_registry_caps_series_cardinality():
    metrics = MetricsRegistry()
    metrics.max_series = 3
    for index in range(20):
        metrics.inc("requests", status=f"custom{index}")
    assert len(metrics._series) <= 3


def test_managed_api_health_readiness_and_metrics_endpoints(tmp_path):
    import json
    import threading
    from urllib.request import urlopen
    from http.server import ThreadingHTTPServer
    from rcag.managed_api import ManagedSettings, ManagedRAGService, make_handler
    settings = ManagedSettings(root=tmp_path / "data", tokens={"t" * 32: "a" * 32})
    service = ManagedRAGService(settings)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        assert json.loads(urlopen(base + "/healthz", timeout=2).read()) == {"status":"ok"}
        assert json.loads(urlopen(base + "/readyz", timeout=2).read()) == {"status":"ready"}
        metrics = urlopen(base + "/metrics", timeout=2).read().decode()
        assert "rcag_api_requests_total" in metrics
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)


def test_non_loopback_bind_requires_explicit_opt_in(tmp_path):
    from rcag.managed_api import ManagedSettings, serve
    from rcag.core import ConfigurationError
    settings = ManagedSettings(root=tmp_path / "data", tokens={"t" * 32: "a" * 32})
    with pytest.raises(ConfigurationError):
        serve(settings, host="0.0.0.0", port=0)


def test_expired_worker_lease_recovers_for_retry_or_dead_letter(tmp_path):
    store = SQLiteJobStore(tmp_path / "jobs.sqlite3")
    first = store.submit({"task":"one"}, max_attempts=2, available_at=1000)
    claimed = store.claim(now=1000, lease_seconds=5)
    assert claimed.status == "running"
    assert store.recover_expired(now=1004) == ()
    recovered = store.recover_expired(now=1005)
    assert len(recovered) == 1 and recovered[0].status == "retrying"
    claimed_again = store.claim(now=1005, lease_seconds=5)
    assert claimed_again.attempts == 2
    final = store.recover_expired(now=1010)
    assert final[0].status == "dead_letter"
    assert final[0].error_type == "WorkerLeaseExpired"


def test_concurrent_workers_claim_distinct_jobs(tmp_path):
    store = SQLiteJobStore(tmp_path / "jobs.sqlite3")
    for i in range(8): store.submit({"n":i})
    claimed=[]
    lock=threading.Lock()
    def worker():
        while True:
            job=store.claim()
            if job is None: break
            with lock: claimed.append(job.job_id)
    threads=[threading.Thread(target=worker) for _ in range(4)]
    for t in threads: t.start()
    for t in threads: t.join(5)
    assert all(not t.is_alive() for t in threads)
    assert len(claimed)==8 and len(set(claimed))==8


def test_multiworker_retry_stress_has_no_lost_jobs(tmp_path):
    store = SQLiteJobStore(tmp_path / "jobs.sqlite3", busy_timeout_ms=15000)
    total = 60
    for i in range(total): store.submit({"n":i}, max_attempts=3)
    seen = {}
    seen_lock = threading.Lock()
    def handler(payload, context):
        with seen_lock:
            attempts = seen.get(payload["n"], 0) + 1
            seen[payload["n"]] = attempts
        if attempts == 1 and payload["n"] % 3 == 0:
            raise RuntimeError("transient")
        return {"n":payload["n"], "attempts":attempts}
    worker = DurableJobWorker(store, handler, base_retry_delay=0, max_retry_delay=0)
    def loop():
        while True:
            result = worker.run_once()
            if result is None: return
    threads = [threading.Thread(target=loop) for _ in range(4)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(20)
    assert all(not thread.is_alive() for thread in threads)
    with store._db() as db:
        counts = db.execute("SELECT status,COUNT(*) n FROM rcag_jobs GROUP BY status").fetchall()
    states = {row["status"]:row["n"] for row in counts}
    assert states == {"succeeded": total}
    assert all(seen[i] == (2 if i % 3 == 0 else 1) for i in range(total))
