"""Behavioral tests for bounded tool execution, isolation and async tools."""
import asyncio
import json
import threading
import time

import pytest

from rcag.core import ComponentError, ConfigurationError
from rcag.stages.agent.tools import ToolExecutor, ToolSpec


def test_tool_executor_constructor_and_registration_validation():
    with pytest.raises(ValueError):
        ToolExecutor(max_iterations=0)
    with pytest.raises(ValueError):
        ToolExecutor(max_workers=0)
    executor = ToolExecutor()
    spec = ToolSpec("echo", lambda text: text, {"text": str}, "read")
    executor.register(spec)
    invalid_specs = [
        ToolSpec("", lambda: None, {}, "read"),
        ToolSpec("echo", lambda: None, {}, "read"),
        ToolSpec("bad-handler", "not-callable", {}, "read"),
        ToolSpec("bad-timeout", lambda: None, {}, "read", timeout_seconds=0),
        ToolSpec("bool-timeout", lambda: None, {}, "read", timeout_seconds=True),
        ToolSpec("bad-mode", lambda: None, {}, "read", execution_mode="async"),
        ToolSpec("bad-permission", lambda: None, {}, ""),
        ToolSpec("bad-schema", lambda: None, [], "read"),
        ToolSpec("bad-key", lambda: None, {1: str}, "read"),
        ToolSpec("bad-type", lambda: None, {"x": "str"}, "read"),
    ]
    for item in invalid_specs:
        with pytest.raises(ConfigurationError, match="Tool name, schema"):
            executor.register(item)
    executor.close()
    executor.close()


def test_tool_executor_validates_calls_permissions_and_serialization():
    with ToolExecutor() as executor:
        executor.register(ToolSpec("echo", lambda text: text, {"text": str}, "read"))
        executor.register(ToolSpec("count", lambda count: count, {"count": int}, "read"))
        executor.register(ToolSpec("unserializable", lambda: {1, 2}, {}, "read"))
        executor.register(ToolSpec("fails", lambda: (_ for _ in ()).throw(RuntimeError("boom")), {}, "read"))

        with pytest.raises(ConfigurationError, match="Unknown tool"):
            executor.execute("missing", {}, permissions=["read"])
        with pytest.raises(ComponentError, match="Permission denied"):
            executor.execute("echo", {"text": "x"}, permissions=[])
        for arguments in (["text"], {}, {"text": "x", "extra": 1}):
            with pytest.raises(ConfigurationError, match="arguments do not match"):
                executor.execute("echo", arguments, permissions=["read"])
        with pytest.raises(ConfigurationError, match="Tool argument 'count' must be int"):
            executor.execute("count", {"count": True}, permissions=["read"])
        assert executor.execute("count", {"count": 3}, permissions=["read"]) == 3
        with pytest.raises(ComponentError, match="non-serializable result"):
            executor.execute("unserializable", {}, permissions=["read"])
        with pytest.raises(ComponentError, match="failed: RuntimeError"):
            executor.execute("fails", {}, permissions=["read"])

    with pytest.raises(ComponentError, match="Tool executor is closed"):
        executor.execute("echo", {"text": "x"}, permissions=["read"])


def test_tool_executor_reports_saturated_capacity():
    entered = threading.Event()
    release = threading.Event()

    def blocker():
        entered.set()
        release.wait(timeout=5)
        return "done"

    executor = ToolExecutor(max_iterations=5, max_workers=1)
    executor.register(ToolSpec("blocker", blocker, {}, "test", timeout_seconds=5))
    try:
        result = {}
        worker = threading.Thread(target=lambda: result.setdefault(
            "value", executor.execute("blocker", {}, permissions=["test"])))
        worker.start()
        assert entered.wait(timeout=5)
        with pytest.raises(ComponentError, match="capacity is saturated"):
            executor.execute("blocker", {}, permissions=["test"])
        release.set()
        worker.join(timeout=5)
        assert result["value"] == "done"
    finally:
        release.set()
        executor.close()


def test_tool_executor_process_mode_success_failure_and_start_error(monkeypatch):
    with ToolExecutor(max_iterations=10, max_workers=2) as executor:
        executor.register(ToolSpec("dump", json.dumps, {"obj": dict}, "read",
                                   timeout_seconds=10, execution_mode="process"))
        executor.register(ToolSpec("parse", json.loads, {"s": str}, "read",
                                   timeout_seconds=10, execution_mode="process"))
        assert json.loads(executor.execute("dump", {"obj": {"a": 1}}, permissions=["read"])) == {"a": 1}
        with pytest.raises(ComponentError, match="failed in isolated process: JSONDecodeError"):
            executor.execute("parse", {"s": "not json"}, permissions=["read"])

    class DummyPipe:
        def close(self):
            pass

    class FailingProcess:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise OSError("cannot start")

    class FakeContext:
        def Pipe(self, duplex=False):
            return DummyPipe(), DummyPipe()

        def Process(self, *args, **kwargs):
            return FailingProcess()

    monkeypatch.setattr("multiprocessing.get_context", lambda method: FakeContext())
    with ToolExecutor() as executor:
        executor.register(ToolSpec("dump", json.dumps, {"obj": dict}, "read",
                                   execution_mode="process"))
        with pytest.raises(ComponentError, match="could not start isolated process"):
            executor.execute("dump", {"obj": {}}, permissions=["read"])


def test_tool_executor_process_exit_without_result(monkeypatch):
    class DummyPipe:
        def __init__(self, has_data):
            self.has_data = has_data
            self.closed = False

        def close(self):
            self.closed = True

        def poll(self):
            return self.has_data

    class ExitedProcess:
        exitcode = 3

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    parent = DummyPipe(False)
    child = DummyPipe(True)

    class FakeContext:
        def Pipe(self, duplex=False):
            return parent, child

        def Process(self, *args, **kwargs):
            return ExitedProcess()

    monkeypatch.setattr("multiprocessing.get_context", lambda method: FakeContext())
    with ToolExecutor() as executor:
        executor.register(ToolSpec("dump", json.dumps, {"obj": dict}, "read",
                                   execution_mode="process"))
        with pytest.raises(ComponentError, match="exited without a result"):
            executor.execute("dump", {"obj": {}}, permissions=["read"])
    assert parent.closed and child.closed


def test_tool_executor_async_tools_handle_success_failure_timeout_and_cancel():
    async def echo(text):
        return text

    async def fail():
        raise RuntimeError("async boom")

    async def slow():
        await asyncio.sleep(1)
        return "late"

    async def cancelled():
        raise asyncio.CancelledError()

    with ToolExecutor(max_iterations=10, max_workers=2) as executor:
        executor.register(ToolSpec("echo", echo, {"text": str}, "read"))
        executor.register(ToolSpec("fail", fail, {}, "read"))
        executor.register(ToolSpec("slow", slow, {}, "read", timeout_seconds=0.01))
        executor.register(ToolSpec("cancel", cancelled, {}, "read"))
        executor.register(ToolSpec("sync", lambda text: text.upper(), {"text": str}, "read"))
        executor.register(ToolSpec("dump", json.dumps, {"obj": dict}, "read",
                                   timeout_seconds=10, execution_mode="process"))

        assert asyncio.run(executor.aexecute("echo", {"text": "hi"}, permissions=["read"])) == "hi"
        with pytest.raises(ComponentError, match="failed: RuntimeError"):
            asyncio.run(executor.aexecute("fail", {}, permissions=["read"]))
        with pytest.raises(ComponentError, match="Async tool 'slow' timed out"):
            asyncio.run(executor.aexecute("slow", {}, permissions=["read"]))
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(executor.aexecute("cancel", {}, permissions=["read"]))
        assert asyncio.run(executor.aexecute("sync", {"text": "ok"}, permissions=["read"])) == "OK"
        assert json.loads(asyncio.run(executor.aexecute("dump", {"obj": {"x": 1}}, permissions=["read"]))) == {"x": 1}
        with pytest.raises(ConfigurationError, match="Unknown tool"):
            asyncio.run(executor.aexecute("missing", {}, permissions=["read"]))
