import os
import threading
from http.server import ThreadingHTTPServer

import pytest

from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.stage_catalog import standard_catalog
from rcag.transport.remote_stage_server import make_remote_stage_handler

TOKEN_ENV = "RCAG_TEST_ENDPOINT_TOKEN"


def _endpoint(url):
    return {"url": url, "token_env": TOKEN_ENV, "timeout_seconds": 2.0,
            "max_request_bytes": 1024 * 1024, "max_response_bytes": 1024 * 1024,
            "allow_insecure_local": True}


def test_endpoint_mode_invokes_each_stage_over_http_and_propagates_trace(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, "test-secret-token")
    catalog = standard_catalog()
    allowed = ["literal/value", "merge/concat"]
    handler = make_remote_stage_handler(catalog, stage_method_ids=allowed, token_env=TOKEN_ENV)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/stages/invoke"
    endpoint = _endpoint(url)
    try:
        raw = {
            "schema_version": "2",
            "pipeline": {"id": "endpoint_pilot", "config": {"transport": {"mode": "endpoint"}}},
            "stages": [
                {"id": "left", "type": "literal", "method": "value", "config": {"value": "alpha"}, "endpoint": endpoint},
                {"id": "right", "type": "literal", "method": "value", "config": {"value": "beta"}, "endpoint": endpoint},
                {"id": "merge", "type": "merge", "method": "concat", "config": {"separator": " "}, "endpoint": endpoint},
            ],
            "connections": [
                {"from": "left.value", "to": "merge.left"},
                {"from": "right.value", "to": "merge.right"},
            ],
            "outputs": [{"from": "merge.value", "name": "answer"}],
        }
        compiled = compile_graph_definition(raw)
        events = []
        from rcag.observability import ExecutionLogger
        result = GraphRuntime(compiled, logger=ExecutionLogger(sink=events.append)).run()
        assert result.status == "succeeded", result.diagnostics
        assert result.outputs == {"answer": "alpha beta"}
        started = [event for event in events if event.get("event") == "remote_stage_started"]
        finished = [event for event in events if event.get("event") == "remote_stage_finished"]
        assert len(started) == 3
        assert len(finished) == 3
        assert all(event.get("trace_id") for event in started + finished)
        assert all(event.get("transport") == "http_endpoint" for event in finished)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_endpoint_mode_requires_explicit_endpoint_for_every_stage():
    raw = {
        "schema_version": "2",
        "pipeline": {"id": "missing_endpoint", "config": {"transport": {"mode": "endpoint"}}},
        "stages": [{"id": "value", "type": "literal", "method": "value", "config": {"value": "x"}}],
        "connections": [], "outputs": [{"from": "value.value", "name": "answer"}],
    }
    with pytest.raises(Exception, match="requires an endpoint"):
        compile_graph_definition(raw)


def test_endpoint_configuration_rejects_http_non_loopback():
    raw = {
        "schema_version": "2",
        "pipeline": {"id": "unsafe_endpoint", "config": {"transport": {"mode": "endpoint"}}},
        "stages": [{"id": "value", "type": "literal", "method": "value", "config": {"value": "x"},
                    "endpoint": {"url": "http://example.com/v1/stages/invoke"}}],
        "connections": [], "outputs": [{"from": "value.value", "name": "answer"}],
    }
    with pytest.raises(Exception, match="non-HTTPS endpoints"):
        compile_graph_definition(raw)


def test_classic_method_pipeline_uses_global_endpoint_for_generated_and_user_stages(monkeypatch):
    from rcag.classic_methods import ClassicMethodPipeline
    monkeypatch.setenv(TOKEN_ENV, "test-secret-token")
    catalog = standard_catalog()
    handler = make_remote_stage_handler(
        catalog, stage_method_ids=["literal/value", "transform/prefix"], token_env=TOKEN_ENV)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/stages/invoke"
    try:
        pipeline = ClassicMethodPipeline(
            [
                {"id": "literal", "type": "literal", "method": "value", "config": {"value": "Ada"}},
                {"id": "prefix", "type": "transform", "method": "prefix", "config": {"prefix": "Hello "}},
            ],
            transport={"mode": "endpoint", "endpoint": _endpoint(url)},
            name="classic_endpoint_pilot",
        )
        result = pipeline.run()
        assert result.status == "succeeded", result.diagnostics
        assert result.outputs == {"prefix_value": "Hello Ada"}
        assert all("endpoint" in stage for stage in pipeline.describe()["stages"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_classic_endpoint_profile_routes_generated_external_input_stage(monkeypatch):
    from rcag.classic_methods import ClassicMethodPipeline
    monkeypatch.setenv(TOKEN_ENV, "test-secret-token")
    catalog = standard_catalog()
    handler = make_remote_stage_handler(
        catalog, stage_method_ids=["input/external", "transform/prefix"], token_env=TOKEN_ENV)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/stages/invoke"
    try:
        pipeline = ClassicMethodPipeline(
            [{"id": "prefix", "type": "transform", "method": "prefix", "config": {"prefix": "Hi "}}],
            transport={"mode": "endpoint", "endpoint": _endpoint(url)},
            name="classic_external_endpoint_pilot",
        )
        result = pipeline.run({"text": "Ada"})
        assert result.status == "succeeded", result.diagnostics
        assert result.outputs == {"prefix_value": "Hi Ada"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
