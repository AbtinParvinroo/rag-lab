"""Bounded, observable plan/act/observe agent for registered trusted tools.

The planner is an explicitly injected callable (or model adapter). Tools must be
registered separately on ToolExecutor and permissions explicitly granted. No
shell, Python evaluator, web action, or filesystem tool is installed by default.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import time
from typing import Any, Callable
from rcag.core import ComponentError, ConfigurationError
from rcag.tools import ToolExecutor

@dataclass(frozen=True)
class AgentAction:
    """One step returned by a trusted planner: 'tool' or 'finish'."""
    kind: str
    tool_id: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    answer: str | None = None

    def __post_init__(self):
        if self.kind not in {"tool", "finish"}:
            raise ConfigurationError("AgentAction.kind must be 'tool' or 'finish'")
        if self.kind == "tool" and (not isinstance(self.tool_id, str) or not self.tool_id or not isinstance(self.arguments, dict)):
            raise ConfigurationError("Agent tool action requires tool_id and arguments mapping")
        if self.kind == "finish" and not isinstance(self.answer, str):
            raise ConfigurationError("Agent finish action requires string answer")

@dataclass(frozen=True)
class AgentObservation:
    step: int
    tool_id: str
    status: str
    value: Any = None
    error: str | None = None
    duration_seconds: float = 0.0

@dataclass
class AgentResult:
    status: str
    answer: str | None
    observations: list[AgentObservation]
    steps: int
    elapsed_seconds: float
    error: str | None = None

class BoundedAgent:
    """Bounded planner loop, with explicit authorized tools and no implicit retries.

    Each planner call sees immutable observation tuples. Timeouts are checked at
    step boundaries; the ToolExecutor enforces each individual tool's timeout.
    A planner that itself blocks cannot be preempted by this synchronous API.
    """
    def __init__(self, planner: Callable[[str, tuple[AgentObservation, ...]], AgentAction],
                 tools: ToolExecutor, *, permissions=(), max_steps=5, deadline_seconds=30.0,
                 stop_on_tool_error=True):
        if not callable(planner) or not isinstance(tools, ToolExecutor):
            raise ConfigurationError("Agent requires a trusted callable planner and ToolExecutor")
        if type(max_steps) is not int or not 1 <= max_steps <= 100:
            raise ConfigurationError("Agent max_steps must be between 1 and 100")
        if type(deadline_seconds) not in (int, float) or not 0 < deadline_seconds <= 3600:
            raise ConfigurationError("Agent deadline_seconds must be between 0 and 3600")
        if not isinstance(permissions, (set, frozenset, list, tuple)) or not all(isinstance(x, str) for x in permissions):
            raise ConfigurationError("Agent permissions must be explicit strings")
        self.planner = planner
        self.tools = tools
        self.permissions = frozenset(permissions)
        self.max_steps = max_steps
        self.deadline_seconds = float(deadline_seconds)
        self.stop_on_tool_error = stop_on_tool_error

    def run(self, task: str, *, cancel_event=None) -> AgentResult:
        if not isinstance(task, str) or not task.strip():
            raise ConfigurationError("Agent task must be a non-empty string")
        start = time.monotonic()
        events: list[AgentObservation] = []
        def finished(status, answer=None, error=None):
            return AgentResult(status, answer, list(events), len(events), time.monotonic() - start, error)
        for number in range(1, self.max_steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                return finished("cancelled", error="Cancellation requested")
            if time.monotonic() - start >= self.deadline_seconds:
                return finished("timed_out", error="Agent deadline elapsed")
            try:
                action = self.planner(task, tuple(events))
            except Exception as exc:
                return finished("failed", error=f"Planner failed: {type(exc).__name__}")
            # A planner may exceed the deadline or be cancelled while executing;
            # its eventual successful return is not proof of a timely result.
            if cancel_event is not None and cancel_event.is_set():
                return finished("cancelled", error="Cancellation requested during planner execution")
            if time.monotonic() - start >= self.deadline_seconds:
                return finished("timed_out", error="Agent deadline elapsed during planner execution")
            if not isinstance(action, AgentAction):
                return finished("failed", error="Planner must return AgentAction")
            if action.kind == "finish":
                return finished("succeeded", answer=action.answer)
            began = time.monotonic()
            try:
                # Neither tools nor the planner are considered implicitly authorized.
                response = self.tools.execute(action.tool_id, action.arguments, permissions=self.permissions)
                events.append(AgentObservation(number, action.tool_id, "succeeded", response,
                                               duration_seconds=time.monotonic() - began))
            except (ComponentError, ConfigurationError) as exc:
                events.append(AgentObservation(number, action.tool_id, "failed", error=str(exc),
                                               duration_seconds=time.monotonic() - began))
                if self.stop_on_tool_error:
                    return finished("failed", error=str(exc))
            if time.monotonic() - start >= self.deadline_seconds:
                return finished("timed_out", error="Agent deadline elapsed")
        return finished("step_limit", error=f"Agent exceeded {self.max_steps} planning steps")
