"""Small deterministic DAG validator and scheduler for contract-aware stage graphs.

This module executes explicitly registered callables only. It does not load code from
pipeline definitions and is not a security sandbox.
"""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from typing import Any, Callable, Mapping
from dataclasses import field
import time
import re

from rcag.core import ConfigurationError, ComponentError, RetryableComponentError


@dataclass(frozen=True)
class GraphStage:
    stage_id: str
    run: Callable[..., Any]
    depends_on: tuple[str, ...] = ()
    input_contracts: Mapping[str, str] | None = None
    output_contract: str = "Any"
    optional: bool = False
    max_attempts: int = 1
    backoff_seconds: float = 0.0

    def __post_init__(self):
        if not isinstance(self.stage_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", self.stage_id):
            raise ConfigurationError(f"Invalid graph stage id: {self.stage_id!r}.")
        if not callable(self.run):
            raise ConfigurationError(f"Stage '{self.stage_id}' run must be callable.")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 5 or type(self.backoff_seconds) not in (int, float) or self.backoff_seconds < 0:
            raise ConfigurationError(f"Stage '{self.stage_id}' invalid retry policy")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ConfigurationError(f"Stage '{self.stage_id}' contains duplicate dependencies.")


@dataclass
class GraphResult:
    status: str
    outputs: dict[str, Any]
    execution_order: list[str]
    errors: dict[str, str]
    diagnostics: dict[str, dict] = field(default_factory=dict)
    # Original Python exceptions are retained in-process for error investigation.
    # These objects are intentionally not part of JSON output or artifact manifests.
    causes: dict[str, BaseException] = field(default_factory=dict)


class StageGraph:
    """Validate and execute a dependency graph with deterministic ready ordering.

    A stage callable receives a mapping of dependency stage IDs to their outputs.
    Independent ready stages may execute concurrently. The first required-stage
    failure stops scheduling new work when fail_fast=True; already-running work
    is drained (never forcibly killed). When False, independent branches continue.
    """
    def __init__(self, stages, *, max_workers=1, fail_fast=True):
        if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
            raise ConfigurationError("max_workers must be a positive integer.")
        if type(fail_fast) is not bool:
            raise ConfigurationError("fail_fast must be a boolean.")
        self.fail_fast = fail_fast
        self.stages = {}
        for stage in stages:
            if not isinstance(stage, GraphStage):
                raise ConfigurationError("stages must contain GraphStage objects.")
            if stage.stage_id in self.stages:
                raise ConfigurationError(f"Duplicate graph stage id '{stage.stage_id}'.")
            self.stages[stage.stage_id] = stage
        if not self.stages:
            raise ConfigurationError("A graph must contain at least one stage.")
        self.max_workers = max_workers
        self._validate()

    def _validate(self):
        for sid, stage in self.stages.items():
            missing = set(stage.depends_on) - self.stages.keys()
            if missing:
                raise ConfigurationError(f"Stage '{sid}' depends on unknown stage(s): {', '.join(sorted(missing))}.")
            contracts = stage.input_contracts or {}
            for dep in stage.depends_on:
                expected = contracts.get(dep)
                actual = self.stages[dep].output_contract
                if expected and expected != "Any" and actual != "Any" and expected != actual:
                    raise ConfigurationError(f"Contract mismatch on edge '{dep}' -> '{sid}': expected {expected}, got {actual}.")
        # Kahn's algorithm, stable lexical tie-breaking; O(V+E) apart from ready sorting.
        indegree = {sid: len(stage.depends_on) for sid, stage in self.stages.items()}
        children = {sid: [] for sid in self.stages}
        for sid, stage in self.stages.items():
            for dep in stage.depends_on:
                children[dep].append(sid)
        ready = sorted(sid for sid, degree in indegree.items() if degree == 0)
        order = []
        while ready:
            sid = ready.pop(0)
            order.append(sid)
            for child in sorted(children[sid]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                    ready.sort()
        if len(order) != len(self.stages):
            cyclic = sorted(sid for sid, degree in indegree.items() if degree)
            raise ConfigurationError(f"Graph contains a cycle involving: {', '.join(cyclic)}.")
        self.topological_order = tuple(order)

    def plan(self):
        return {"stage_order": list(self.topological_order), "max_workers": self.max_workers, "fail_fast": self.fail_fast,
                "edges": [{"from": dep, "to": sid} for sid in self.topological_order
                          for dep in sorted(self.stages[sid].depends_on)]}

    def run(self, inputs: Mapping[str, Any] | None = None, *, cancel_event=None, observer=None):
        """Execute a DAG with bounded concurrency and explicit failure semantics.

        A failed *required* stage halts future scheduling only in fail-fast mode.
        Already-running synchronous callables are drained; no unsafe thread kill.
        With fail_fast=False, independent branches can finish, but all descendants
        requiring missing output are marked blocked. RetryableComponentError is the
        only automatically retryable exception; cancellation stops retry backoff.
        """
        import uuid
        outputs, errors, completed, diagnostics, causes = {}, {}, [], {}, {}
        def notify(**fields):
            if observer is not None:
                # Logging is an explicitly configured audit dependency: surface
                # sink failures rather than silently dropping required events.
                observer(fields)

        pending = set(self.stages)
        running = {}
        inputs = dict(inputs or {})
        execution_id = uuid.uuid4().hex
        started = time.perf_counter()

        def is_cancelled():
            return bool(cancel_event is not None and cancel_event.is_set())

        def call(stage, payload):
            began = time.perf_counter()
            attempts = 0
            while attempts < stage.max_attempts:
                if is_cancelled():
                    return None, ComponentError("Cancellation requested"), began, time.perf_counter(), attempts, True
                attempts += 1
                try:
                    output = stage.run(payload)
                    return output, None, began, time.perf_counter(), attempts, False
                except RetryableComponentError as exc:
                    if attempts >= stage.max_attempts:
                        return None, exc, began, time.perf_counter(), attempts, False
                    delay = min(stage.backoff_seconds * (2 ** (attempts - 1)), 5.0)
                    if delay:
                        if cancel_event is not None and cancel_event.wait(delay):
                            return None, ComponentError("Cancellation requested"), began, time.perf_counter(), attempts, True
                        elif cancel_event is None:
                            time.sleep(delay)
                except Exception as exc:
                    return None, exc, began, time.perf_counter(), attempts, False
            raise AssertionError("unreachable")

        fail_fast_triggered = False
        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="rcag-graph") as pool:
            while pending or running:
                cancelled = is_cancelled()
                if not cancelled and not fail_fast_triggered:
                    # Only materialized successful outputs satisfy dependencies.
                    ready = sorted(sid for sid in pending if all(dep in outputs for dep in self.stages[sid].depends_on))
                    while ready and len(running) < self.max_workers:
                        sid = ready.pop(0)
                        pending.remove(sid)
                        payload = {"inputs": inputs,
                                   "dependencies": {dep: outputs[dep] for dep in self.stages[sid].depends_on},
                                   "execution_id": execution_id}
                        notify(event="stage_started", trace_id=execution_id, execution_id=execution_id,
                               stage_id=sid, state="running")
                        running[pool.submit(call, self.stages[sid], payload)] = sid
                if not running:
                    for sid in sorted(pending):
                        if is_cancelled():
                            state, message = "cancelled", "cancelled before start"
                        elif fail_fast_triggered:
                            state, message = "skipped", "not started due to fail_fast"
                        else:
                            state, message = "blocked", "blocked by unavailable dependency"
                        errors[sid] = message
                        notify(event="stage_finished", trace_id=execution_id, execution_id=execution_id,
                               stage_id=sid, state=state, attempts=0)
                        diagnostics[sid] = {"state": state, "attempts": 0,
                                            "execution_id": execution_id}
                    pending.clear()
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in sorted(done, key=lambda f: running[f]):
                    sid = running.pop(future)
                    try:
                        value, exc, begin, end, attempts, was_cancelled = future.result()
                    except BaseException as exc:
                        # Unexpected worker/future failures are never reported as success.
                        value, begin, end, attempts, was_cancelled = None, started, time.perf_counter(), 0, False
                    state = "cancelled" if was_cancelled else "failed" if exc else "succeeded"
                    diagnostics[sid] = {"state": state, "attempts": attempts,
                                        "start_seconds": begin - started, "end_seconds": end - started,
                                        "duration_seconds": end - begin, "execution_id": execution_id}
                    notify(event="stage_finished", trace_id=execution_id, execution_id=execution_id,
                           stage_id=sid, state=state, attempts=attempts,
                           duration_seconds=end - begin,
                           error_type=type(exc).__name__ if exc else None)
                    if exc is not None:
                        causes[sid] = exc
                        errors[sid] = f"Stage '{sid}' {type(exc).__name__}: {exc}"
                        diagnostics[sid]["error_type"] = type(exc).__name__
                        if not self.stages[sid].optional and self.fail_fast:
                            fail_fast_triggered = True
                    else:
                        outputs[sid] = value
                        completed.append(sid)
                # Propagate missing required dependency transitively without
                # executing affected nodes. In fail-fast mode a blocked required
                # stage is itself a failure that prevents subsequent launches.
                changed = True
                while changed:
                    changed = False
                    for sid in sorted(pending):
                        failed_deps = [dep for dep in self.stages[sid].depends_on if dep in errors]
                        if not failed_deps:
                            continue
                        pending.remove(sid)
                        errors[sid] = f"blocked by failed dependency: {', '.join(sorted(failed_deps))}"
                        notify(event="stage_finished", trace_id=execution_id, execution_id=execution_id,
                               stage_id=sid, state="blocked", blocked_by=sorted(failed_deps))
                        diagnostics[sid] = {"state": "blocked", "attempts": 0,
                                            "execution_id": execution_id, "blocked_by": sorted(failed_deps)}
                        if not self.stages[sid].optional and self.fail_fast:
                            fail_fast_triggered = True
                        changed = True
        status = "cancelled" if is_cancelled() else (
            "failed" if any(not self.stages[sid].optional for sid in errors)
            else "partial" if errors else "succeeded")
        return GraphResult(status, outputs, completed, errors, diagnostics, causes)
