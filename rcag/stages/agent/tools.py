import asyncio
import concurrent.futures
import json
import multiprocessing
import threading
from dataclasses import dataclass
from typing import Any, Callable
from rcag.core import ComponentError, ConfigurationError

@dataclass(frozen=True)
class ToolSpec:
    name: str
    handler: Callable[..., Any]
    input_schema: dict[str, type]
    permission: str
    timeout_seconds: float = 5.0
    execution_mode: str = "thread"

class ToolExecutor:
    """Authorized tool execution with bounded threads and optional killable process isolation.

    A timed-out thread cannot be forcibly stopped; its capacity remains occupied until it exits.
    Use execution_mode='process' for trusted, picklable callables that require a hard timeout.
    """
    def __init__(self, max_iterations: int = 5, max_workers: int = 4):
        if max_iterations < 1 or max_workers < 1:
            raise ValueError("max_iterations and max_workers must be positive.")
        self.max_iterations = max_iterations
        self.max_workers = max_workers
        self._tools = {}
        self._calls = 0
        self._lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="rcag-tool")
        self._capacity = threading.BoundedSemaphore(max_workers)
        self._closed = False

    def register(self, spec: ToolSpec):
        if (not isinstance(spec.name, str) or not spec.name or spec.name in self._tools or not callable(spec.handler)
                or not isinstance(spec.timeout_seconds, (int, float)) or isinstance(spec.timeout_seconds, bool)
                or spec.timeout_seconds <= 0 or spec.execution_mode not in {"thread", "process"}
                or not isinstance(spec.permission, str) or not spec.permission
                or not isinstance(spec.input_schema, dict)
                or not all(isinstance(key, str) and isinstance(value, type) for key, value in spec.input_schema.items())):
            raise ConfigurationError("Tool name, schema, permission, handler, timeout, and execution_mode must be valid.")
        self._tools[spec.name] = spec

    def _validate(self, name, arguments, permissions):
        if self._closed:
            raise ComponentError("Tool executor is closed.")
        with self._lock:
            if self._calls >= self.max_iterations:
                raise ComponentError("Tool iteration limit exceeded.")
        if name not in self._tools:
            raise ConfigurationError(f"Unknown tool '{name}'.")
        spec = self._tools[name]
        if spec.permission not in set(permissions):
            raise ComponentError(f"Permission denied for tool '{name}'.")
        if not isinstance(arguments, dict) or set(arguments) != set(spec.input_schema):
            raise ConfigurationError(f"Tool '{name}' arguments do not match its schema.")
        for key, expected in spec.input_schema.items():
            if not isinstance(arguments[key], expected) or expected is int and isinstance(arguments[key], bool):
                raise ConfigurationError(f"Tool argument '{key}' must be {expected.__name__}.")
        with self._lock:
            if self._calls >= self.max_iterations:
                raise ComponentError("Tool iteration limit exceeded.")
            self._calls += 1
        return spec

    @staticmethod
    def _process_entry(connection, handler, arguments):
        try:
            connection.send((True, handler(**arguments)))
        except BaseException as exc:
            connection.send((False, type(exc).__name__))
        finally:
            connection.close()

    def _execute_process(self, spec, arguments):
        # ``spawn`` re-imports the caller's main module and can consume most of a
        # short tool deadline before the handler starts (notably on Linux CI).
        # Prefer fork where available; Windows and other platforms retain spawn.
        methods = multiprocessing.get_all_start_methods()
        context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=self._process_entry, args=(child, spec.handler, arguments), daemon=True)
        try:
            process.start()
        except Exception as exc:
            child.close()
            parent.close()
            raise ComponentError(f"Tool '{spec.name}' could not start isolated process; verify handler and arguments are picklable: {type(exc).__name__}.") from exc
        child.close()
        process.join(spec.timeout_seconds)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(timeout=1.0)
            parent.close()
            raise ComponentError(f"Tool '{spec.name}' exceeded its process timeout and was terminated.")
        try:
            if not parent.poll():
                raise ComponentError(f"Tool '{spec.name}' process exited without a result (exit code {process.exitcode}).")
            success, payload = parent.recv()
        finally:
            parent.close()
        if not success:
            raise ComponentError(f"Tool '{spec.name}' failed in isolated process: {payload}.")
        return payload

    def _execute_thread(self, spec, arguments):
        if not self._capacity.acquire(blocking=False):
            raise ComponentError("Tool execution capacity is saturated; retry after an active tool completes.")
        try:
            future = self._executor.submit(spec.handler, **arguments)
        except Exception:
            self._capacity.release()
            raise
        future.add_done_callback(lambda _: self._capacity.release())
        try:
            result = future.result(timeout=spec.timeout_seconds)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise ComponentError(f"Tool '{spec.name}' timed out while waiting. A running Python thread cannot be forcibly terminated; its worker capacity remains reserved until it exits.") from exc
        except Exception as exc:
            raise ComponentError(f"Tool '{spec.name}' failed: {type(exc).__name__}") from exc
        return self._serialize_result(spec, result)

    def _execute_isolated_bounded(self, spec, arguments):
        if not self._capacity.acquire(blocking=False):
            raise ComponentError("Tool execution capacity is saturated; retry after an active tool completes.")
        try:
            return self._serialize_result(spec, self._execute_process(spec, arguments))
        except ComponentError:
            raise
        except Exception as exc:
            raise ComponentError(f"Tool '{spec.name}' isolated process failed: {type(exc).__name__}.") from exc
        finally:
            self._capacity.release()

    def execute(self, name: str, arguments: dict, permissions=()):
        spec = self._validate(name, arguments, permissions)
        if spec.execution_mode == "process":
            return self._execute_isolated_bounded(spec, arguments)
        return self._execute_thread(spec, arguments)

    @staticmethod
    def _serialize_result(spec, result):
        try:
            json.dumps(result)
        except (TypeError, ValueError) as exc:
            raise ComponentError(f"Tool '{spec.name}' returned a non-serializable result.") from exc
        return result

    async def aexecute(self, name: str, arguments: dict, permissions=()):
        spec = self._validate(name, arguments, permissions)
        if asyncio.iscoroutinefunction(spec.handler):
            try:
                result = await asyncio.wait_for(spec.handler(**arguments), timeout=spec.timeout_seconds)
            except asyncio.TimeoutError as exc:
                raise ComponentError(f"Async tool '{name}' timed out; coroutine cancellation was requested.") from exc
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise ComponentError(f"Tool '{name}' failed: {type(exc).__name__}") from exc
            return self._serialize_result(spec, result)
        if spec.execution_mode == "process":
            return await asyncio.to_thread(self._execute_isolated_bounded, spec, arguments)
        return await asyncio.to_thread(self._execute_thread, spec, arguments)

    def close(self, wait=True):
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=wait, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
