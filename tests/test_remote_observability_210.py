from __future__ import annotations

import ast
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from rcag.core import ComponentError, ConfigurationError, RetryableComponentError
from rcag.transport.remote_stage import RemoteStageClient, RemoteStageProcessor
from rcag.observability_otlp import OTLPHTTPSpanLogger


class _ServerState:
    def __init__(self):
        self.status = 200
        self.content_type = "application/json"
        self.body = None
        self.requests = []
        self.redirect = None


@pytest.fixture
def local_http_server():
    state = _ServerState()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            state.requests.append({"path": self.path, "headers": dict(self.headers), "raw": raw})
            self.send_response(state.status)
            if state.redirect:
                self.send_header("Location", state.redirect)
            self.send_header("Content-Type", state.content_type)
            self.end_headers()
            if state.body is not None:
                body = state.body
            elif self.path.endswith("/v1/traces"):
                body = b"{}"
            else:
                from rcag.transport.codec import SafeJSONCodec
                payload = json.loads(raw)
                wire_outputs = json.loads(SafeJSONCodec().dumps({"value": "ok"}).decode())
                body = json.dumps({"protocol_version": 1, "trace_id": payload["trace_id"],
                                   "outputs": wire_outputs}).encode()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_builtin_dispatch_is_thin_and_implementations_are_stage_local():
    import rcag.stages.builtin_processors as dispatch
    from rcag.stage_catalog import standard_catalog

    source = Path(dispatch.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    implementation_functions = [node.name for node in tree.body
                                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    assert implementation_functions == []
    catalog = standard_catalog()
    assert len(catalog.methods()) == 86
    for spec in catalog.methods():
        assert spec.processor is not None
        expected_prefix = f"rcag.stages.{spec.stage_type}.processors"
        assert spec.processor.__module__ == expected_prefix, (spec.stage_type, spec.method, spec.processor.__module__)
        schema = Path(dispatch.__file__).parent / spec.stage_type / "schema.json"
        assert schema.is_file(), f"missing stage-local schema for {spec.stage_type}/{spec.method}"


def test_remote_stage_client_uses_protocol_and_bearer_token(local_http_server, monkeypatch):
    state, base = local_http_server
    monkeypatch.setenv("RCAG_TEST_REMOTE_TOKEN", "test-secret")
    client = RemoteStageClient(base + "/stage", expected_outputs=["value"], token_env="RCAG_TEST_REMOTE_TOKEN",
                               allow_insecure_local=True)
    result = client.invoke("transform/normalize", inputs={"text": "hello"}, config={}, trace_id="trace-abc")
    assert result == {"value": "ok"}
    req = state.requests[-1]
    payload = json.loads(req["raw"])
    assert payload["protocol_version"] == 1
    assert payload["stage_method_id"] == "transform/normalize"
    assert req["headers"]["Authorization"] == "Bearer test-secret"
    assert req["headers"]["Idempotency-Key"]


def test_remote_stage_processor_uses_execution_and_stage_context(local_http_server):
    _state, base = local_http_server
    client = RemoteStageClient(base + "/stage", expected_outputs=["value"], allow_insecure_local=True)
    processor = RemoteStageProcessor(client, "transform/normalize")
    class Context:
        execution_id = "exec-1"
        stage_id = "stage-a"
    assert processor({"text": "x"}, {}, Context()) == {"value": "ok"}


def test_remote_endpoint_security_and_configuration_guards():
    with pytest.raises(ConfigurationError):
        RemoteStageClient("http://example.com/stage", expected_outputs=["value"])
    with pytest.raises(ConfigurationError):
        RemoteStageClient("https://user:password@example.com/stage", expected_outputs=["value"])
    with pytest.raises(ConfigurationError):
        RemoteStageClient("https://example.com/stage#fragment", expected_outputs=["value"])
    with pytest.raises(ConfigurationError):
        RemoteStageClient("http://127.0.0.1/stage", expected_outputs=["value"], allow_insecure_local=1)


def test_remote_client_rejects_wrong_ports_non_json_and_oversized_payload(local_http_server):
    state, base = local_http_server
    client = RemoteStageClient(base + "/stage", expected_outputs=["value"], allow_insecure_local=True)
    small_request = RemoteStageClient(base + "/stage", expected_outputs=["value"], max_request_bytes=10,
                                      allow_insecure_local=True)
    with pytest.raises(ConfigurationError, match="exceeds max_request_bytes"):
        small_request.invoke("transform/normalize", inputs={"text": "a long value"}, trace_id="t")
    from rcag.transport.codec import SafeJSONCodec
    wire_wrong_outputs = json.loads(SafeJSONCodec().dumps({"unexpected": 1}).decode())
    state.body = json.dumps({"protocol_version": 1, "trace_id": "t", "outputs": wire_wrong_outputs}).encode()
    with pytest.raises(ComponentError, match="output ports"):
        client.invoke("transform/normalize", inputs={}, trace_id="t")
    state.body = b"{bad json"
    with pytest.raises(ComponentError, match="valid finite JSON"):
        client.invoke("transform/normalize", inputs={}, trace_id="t")
    state.body = b"x" * 100
    small = RemoteStageClient(base + "/stage", expected_outputs=["value"], max_response_bytes=10,
                              allow_insecure_local=True)
    with pytest.raises(ComponentError, match="exceeds max_response_bytes"):
        small.invoke("transform/normalize", inputs={}, trace_id="t")
    state.body = None
    state.content_type = "text/plain"
    with pytest.raises(ComponentError, match="Content-Type"):
        client.invoke("transform/normalize", inputs={}, trace_id="t")


def test_remote_client_classifies_transient_http_status(local_http_server):
    state, base = local_http_server
    state.status = 503
    client = RemoteStageClient(base + "/stage", expected_outputs=["value"], allow_insecure_local=True)
    with pytest.raises(RetryableComponentError, match="transient HTTP status 503"):
        client.invoke("transform/normalize", inputs={}, trace_id="t")


def test_remote_client_does_not_follow_redirects(local_http_server):
    state, base = local_http_server
    state.status = 302
    state.redirect = "http://127.0.0.1:1/steal"
    client = RemoteStageClient(base + "/stage", expected_outputs=["value"], allow_insecure_local=True)
    with pytest.raises(ComponentError, match="redirects are not followed"):
        client.invoke("transform/normalize", inputs={}, trace_id="t")
    assert len(state.requests) == 1


def test_otlp_logger_emits_valid_sanitized_span(local_http_server, monkeypatch):
    state, base = local_http_server
    logger = OTLPHTTPSpanLogger(base + "/v1/traces", allow_insecure_local=True)
    start = logger.emit(event="stage_started", trace_id="trace-test", execution_id="exec-1",
                        stage_id="retrieve", method_id="retrieval/hyde", state="running", prompt="secret")
    assert "prompt" not in start
    finish = logger.emit(event="stage_finished", trace_id="trace-test", execution_id="exec-1",
                         stage_id="retrieve", method_id="retrieval/hyde", state="succeeded",
                         duration_seconds=0.01, prompt="secret", error_type=None)
    assert "prompt" not in finish
    assert len(state.requests) == 1
    request = state.requests[0]
    payload = json.loads(request["raw"])
    span = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert len(span["traceId"]) == 32
    assert len(span["spanId"]) == 16
    assert span["status"]["code"] == 1
    attrs = {item["key"]: item["value"] for item in span["attributes"]}
    assert attrs["rcag.stage_id"]["stringValue"] == "retrieve"
    serialized = json.dumps(payload)
    assert "secret" not in serialized and "prompt" not in serialized
    assert logger.pending_span_count() == 0
    logger.emit(event="stage_started", trace_id="trace-failed", execution_id="exec-2",
                stage_id="retrieve", method_id="retrieval/hyde", state="running")
    logger.emit(event="stage_finished", trace_id="trace-failed", execution_id="exec-2",
                stage_id="retrieve", method_id="retrieval/hyde", state="failed",
                duration_seconds=0.02, error_type="ComponentError")
    failed_payload = json.loads(state.requests[-1]["raw"])
    failed_span = failed_payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert failed_span["status"]["code"] == 2


def test_otlp_endpoint_requires_tls_except_explicit_loopback():
    with pytest.raises(ConfigurationError):
        OTLPHTTPSpanLogger("http://collector.example.com/v1/traces")
    with pytest.raises(ConfigurationError):
        OTLPHTTPSpanLogger("https://user:pass@collector.example.com/v1/traces")
    with pytest.raises(ConfigurationError):
        OTLPHTTPSpanLogger("http://127.0.0.1/v1/traces", allow_insecure_local="yes")

class FakeRedisStreams:
    def __init__(self):
        self.streams = {}
        self.groups = {}
        self.pending = {}
        self.counter = 0

    def xgroup_create(self, name, groupname, id="0-0", mkstream=False):
        if groupname in self.groups:
            raise RuntimeError("BUSYGROUP Consumer Group name already exists")
        self.streams.setdefault(name, [])
        self.groups[groupname] = {"stream": name, "last": "0-0"}

    def xadd(self, name, fields, **kwargs):
        self.counter += 1
        message_id = f"{self.counter}-0"
        self.streams.setdefault(name, []).append((message_id, dict(fields)))
        return message_id

    def xreadgroup(self, groupname, consumername, streams, count=1, block=None):
        stream, marker = next(iter(streams.items()))
        assert marker == ">"
        group = self.groups[groupname]
        rows = []
        for message_id, fields in self.streams[stream]:
            if message_id > group["last"]:
                rows.append((message_id, fields))
                self.pending[message_id] = {"consumer": consumername, "fields": fields}
                group["last"] = message_id
                if len(rows) >= count:
                    break
        return [(stream, rows)] if rows else []

    def xautoclaim(self, name, groupname, consumername, min_idle_time, start_id="0-0", count=1):
        rows = []
        for message_id, pending in list(self.pending.items()):
            if message_id >= start_id:
                pending["consumer"] = consumername
                rows.append((message_id, pending["fields"]))
                if len(rows) >= count:
                    break
        return ("0-0", rows, [])

    def xack(self, name, groupname, message_id):
        return int(self.pending.pop(message_id, None) is not None)

    def xdel(self, name, message_id):
        self.streams[name] = [row for row in self.streams[name] if row[0] != message_id]
        return 1


def test_redis_stream_queue_and_worker_ack_only_after_success():
    from rcag.execution.redis_streams import RedisStreamsQueue, RedisStreamsWorker

    redis = FakeRedisStreams()
    queue = RedisStreamsQueue(redis, stream="rcag:test", group="workers")
    message_id = queue.enqueue({"pipeline_id": "p1", "inputs": {"query": "hello"}}, job_id="job-1")
    assert message_id == "1-0"
    worker = RedisStreamsWorker(queue, lambda payload: {"answer": payload["inputs"]["query"].upper()})
    result = worker.run_once("worker-a", block_ms=0)
    assert result.status == "succeeded"
    assert result.result == {"answer": "HELLO"}
    assert message_id not in redis.pending

    queue.enqueue({"run": "fail"}, job_id="job-2")
    failed_worker = RedisStreamsWorker(queue, lambda _payload: (_ for _ in ()).throw(ValueError("boom")))
    failed = failed_worker.run_once("worker-a", block_ms=0)
    assert failed.status == "failed_pending"
    assert failed.error_type == "ValueError"
    assert failed.message_id in redis.pending


def test_redis_stream_queue_validates_payload_and_reclaims_pending():
    from rcag.execution.redis_streams import RedisStreamsQueue, RedisStreamsWorker

    redis = FakeRedisStreams()
    queue = RedisStreamsQueue(redis, stream="rcag:test", group="workers", max_payload_bytes=20)
    with pytest.raises(ConfigurationError, match="exceeds max_payload_bytes"):
        queue.enqueue({"long": "x" * 100})

    queue = RedisStreamsQueue(redis, stream="rcag:test2", group="workers2")
    message_id = queue.enqueue({"value": 1}, job_id="job-3")
    claimed = queue.claim("worker-a", block_ms=0)
    assert claimed[0].message_id == message_id
    worker = RedisStreamsWorker(queue, lambda payload: payload["value"] + 1)
    result = worker.run_once("worker-b", reclaim_idle_ms=1, block_ms=0)
    assert result.status == "succeeded"
    assert result.result == 2
    assert message_id not in redis.pending


def test_redis_stream_queue_requires_xautoclaim_support_for_recovery():
    from rcag.execution.redis_streams import RedisStreamsQueue

    class MinimalRedis:
        def xadd(self, *args, **kwargs): return "1-0"
        def xgroup_create(self, *args, **kwargs): pass
        def xreadgroup(self, *args, **kwargs): return []
        def xack(self, *args, **kwargs): return 1

    queue = RedisStreamsQueue(MinimalRedis())
    with pytest.raises(ConfigurationError, match="XAUTOCLAIM"):
        queue.claim_stale("worker", min_idle_ms=10)


def test_remote_stage_server_and_client_round_trip_typed_rcag_values(monkeypatch):
    from rcag.core import Document
    from rcag.contracts.stage_io import DocumentBatch, ChunkBatch
    from rcag.stage_catalog import standard_catalog
    from rcag.transport.remote_stage_server import make_remote_stage_handler

    monkeypatch.setenv("RCAG_REMOTE_STAGE_TOKEN", "server-secret")
    handler = make_remote_stage_handler(standard_catalog(), stage_method_ids=["chunking/recursive"],
                                       token_env="RCAG_REMOTE_STAGE_TOKEN")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/stages/invoke"
        client = RemoteStageClient(endpoint, expected_outputs=["chunks"], token_env="RCAG_REMOTE_STAGE_TOKEN",
                                   allow_insecure_local=True)
        document = Document("doc-1", "A short document with several words.", "memory.txt", {"tenant": "alpha"})
        outputs = client.invoke("chunking/recursive", inputs={"documents": DocumentBatch((document,))},
                                config={"chunk_size": 16, "overlap": 2}, trace_id="trace-roundtrip")
        assert isinstance(outputs["chunks"], ChunkBatch)
        assert outputs["chunks"].chunks
        assert all(chunk.doc_id == "doc-1" for chunk in outputs["chunks"].chunks)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_remote_stage_server_rejects_unauthenticated_and_non_allowlisted_calls(monkeypatch):
    from rcag.stage_catalog import standard_catalog
    from rcag.transport.remote_stage_server import make_remote_stage_handler

    monkeypatch.setenv("RCAG_REMOTE_STAGE_TOKEN", "server-secret")
    handler = make_remote_stage_handler(standard_catalog(), stage_method_ids=["transform/normalize"],
                                       token_env="RCAG_REMOTE_STAGE_TOKEN")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        import urllib.error
        import urllib.request
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/stages/invoke"
        request = urllib.request.Request(endpoint, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as unauthorized:
            urllib.request.urlopen(request, timeout=2)
        assert unauthorized.value.code == 401

        client = RemoteStageClient(endpoint, expected_outputs=["evidence"], token_env="RCAG_REMOTE_STAGE_TOKEN",
                                   allow_insecure_local=True)
        with pytest.raises(ComponentError, match="HTTP status 400"):
            client.invoke("retrieval/hyde", inputs={"query": "q"}, config={}, trace_id="trace-denied")
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_remote_stage_server_idempotency_replays_success_and_rejects_key_reuse(monkeypatch):
    from dataclasses import replace
    from rcag.stage_catalog import standard_catalog
    from rcag.transport.remote_stage_server import make_remote_stage_handler

    monkeypatch.setenv("RCAG_REMOTE_STAGE_TOKEN", "server-secret")
    catalog = standard_catalog()
    original = catalog.get(("transform", "normalize"))
    calls = {"count": 0}

    def counted(ports, config, context):
        calls["count"] += 1
        return original.processor(ports, config, context)

    catalog._methods[("transform", "normalize")] = replace(original, processor=counted)
    handler = make_remote_stage_handler(catalog, stage_method_ids=["transform/normalize"],
                                       token_env="RCAG_REMOTE_STAGE_TOKEN")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/stages/invoke"
        client = RemoteStageClient(endpoint, expected_outputs=["value"], token_env="RCAG_REMOTE_STAGE_TOKEN",
                                   allow_insecure_local=True)
        assert client.invoke("transform/normalize", inputs={"text": "  hello  world "}, trace_id="trace-idem")["value"] == "hello world"
        assert client.invoke("transform/normalize", inputs={"text": "  hello  world "}, trace_id="trace-idem")["value"] == "hello world"
        assert calls["count"] == 1
        with pytest.raises(ComponentError, match="HTTP status 409"):
            client.invoke("transform/normalize", inputs={"text": "different"}, trace_id="trace-idem")
        assert calls["count"] == 1
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_safe_json_codec_rejects_duplicate_object_keys():
    from rcag.transport.codec import SafeJSONCodec
    with pytest.raises(ComponentError, match="not valid UTF-8 JSON"):
        SafeJSONCodec().loads(b'{"schema_version":1,"schema_version":1,"value":1}')


def test_catalog_bound_remote_processor_validates_contract_locally(local_http_server):
    from rcag.transport.remote_stage import create_remote_stage_processor
    _state, base = local_http_server
    processor = create_remote_stage_processor("transform/normalize", base + "/stage", allow_insecure_local=True)

    class Context:
        execution_id = "exec-remote"
        stage_id = "normalize-stage"

    assert processor({"text": " hi "}, {}, Context()) == {"value": "ok"}
    with pytest.raises(ComponentError, match="port 'text'"):
        processor({"text": 7}, {}, Context())


def test_remote_stage_server_serializes_concurrent_duplicate_idempotency_keys(monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from rcag.stage_catalog import standard_catalog
    from rcag.transport.remote_stage_server import make_remote_stage_handler

    monkeypatch.setenv("RCAG_REMOTE_STAGE_TOKEN", "server-secret")
    catalog = standard_catalog()
    original = catalog.get(("transform", "normalize"))
    calls = {"count": 0}
    call_lock = threading.Lock()

    def counted(ports, config, context):
        with call_lock:
            calls["count"] += 1
        time.sleep(0.1)
        return original.processor(ports, config, context)

    catalog._methods[("transform", "normalize")] = replace(original, processor=counted)
    handler = make_remote_stage_handler(catalog, stage_method_ids=["transform/normalize"],
                                       token_env="RCAG_REMOTE_STAGE_TOKEN")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/stages/invoke"
        client = RemoteStageClient(endpoint, expected_outputs=["value"], token_env="RCAG_REMOTE_STAGE_TOKEN",
                                   allow_insecure_local=True)
        def call():
            return client.invoke("transform/normalize", inputs={"text": "same request"}, trace_id="trace-concurrent")
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _n: call(), range(2)))
        assert results == [{"value": "same request"}, {"value": "same request"}]
        assert calls["count"] == 1
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_catalog_bound_remote_processor_validates_remote_output_contract(local_http_server):
    from rcag.transport.codec import SafeJSONCodec
    from rcag.transport.remote_stage import create_remote_stage_processor
    state, base = local_http_server
    state.body = json.dumps({"protocol_version": 1, "trace_id": "exec-bad-output",
                             "outputs": json.loads(SafeJSONCodec().dumps({"value": 123}).decode())}).encode()
    processor = create_remote_stage_processor("transform/normalize", base + "/stage", allow_insecure_local=True)

    class Context:
        execution_id = "exec-bad-output"
        stage_id = "normalize-stage"

    with pytest.raises(ComponentError, match="expected Text"):
        processor({"text": "hi"}, {}, Context())
