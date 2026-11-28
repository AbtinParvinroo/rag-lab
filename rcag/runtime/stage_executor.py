"""Contract-validating stage executor with explicit state transitions and bounded retries."""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Any
from ..contracts import StageContext, StageInput, StageOutput
from ..core import ComponentError, ConfigurationError, RetryableComponentError
from .state_machine import StageStateMachine

@dataclass(frozen=True)
class RetryPolicy:
    """Retry only explicitly transient failures; max_attempts includes the first call."""
    max_attempts: int = 1
    backoff_seconds: float = 0.0
    max_backoff_seconds: float = 5.0

    def __post_init__(self):
        if not isinstance(self.max_attempts, int) or isinstance(self.max_attempts, bool) or self.max_attempts < 1:
            raise ConfigurationError("RetryPolicy.max_attempts must be a positive integer.")
        for name, value in (("backoff_seconds", self.backoff_seconds), ("max_backoff_seconds", self.max_backoff_seconds)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                raise ConfigurationError(f"RetryPolicy.{name} must be a non-negative number.")

class StageExecutor:
    def __init__(self, processor, *, pipeline_name: str, execution_id: str, retry_policy: RetryPolicy | None = None):
        self.processor = processor
        self.pipeline_name = pipeline_name
        self.execution_id = execution_id
        self.retry_policy = retry_policy or RetryPolicy()

    def execute(self, stage_id: str, value: Any, *, input_type: type, output_type: type, config=None) -> tuple[Any, dict]:
        if not isinstance(value, input_type):
            raise ComponentError(f"Stage '{stage_id}' input contract violation: expected {input_type.__name__}, got {type(value).__name__}.")
        effective_config = dict(config or {})
        context = StageContext(self.pipeline_name, self.execution_id, stage_id, effective_config)
        stage_input = StageInput(value=value, context=context)
        validator = getattr(self.processor, "validate_config", None)
        if callable(validator):
            validator(effective_config)
        state = StageStateMachine([stage_id])
        state.transition(stage_id, "ready")
        started = time.perf_counter()
        attempts = 0
        while True:
            attempts += 1
            state.transition(stage_id, "running", metadata={"attempt": attempts})
            try:
                result = self.processor.process(stage_input)
                if not isinstance(result, StageOutput):
                    raise ComponentError(f"Stage '{stage_id}' output contract violation: processor must return StageOutput.")
                if not isinstance(result.value, output_type):
                    raise ComponentError(f"Stage '{stage_id}' output contract violation: expected {output_type.__name__}, got {type(result.value).__name__}.")
                if result.context.execution_id != self.execution_id or result.context.stage_id != stage_id:
                    raise ComponentError(f"Stage '{stage_id}' returned a mismatched execution context.")
                if not isinstance(result.diagnostics, dict):
                    raise ComponentError(f"Stage '{stage_id}' diagnostics must be a mapping.")
                state.transition(stage_id, "succeeded", metadata={"attempt": attempts})
                elapsed = time.perf_counter() - started
                return result.value, {"stage_id": stage_id, "duration_seconds": elapsed,
                                      "attempts": attempts, "state": "succeeded",
                                      "diagnostics": dict(result.diagnostics),
                                      **{key: value for key, value in result.diagnostics.items()
                                         if key not in {"stage_id", "duration_seconds", "attempts", "state", "diagnostics"}}}
            except RetryableComponentError as exc:
                if attempts >= self.retry_policy.max_attempts:
                    state.transition(stage_id, "failed", metadata={"attempt": attempts, "error_type": type(exc).__name__})
                    raise ComponentError(f"Stage '{stage_id}' exhausted {attempts} attempt(s) after a retryable failure.") from exc
                state.transition(stage_id, "retrying", metadata={"attempt": attempts, "error_type": type(exc).__name__})
                delay = min(self.retry_policy.backoff_seconds * (2 ** (attempts - 1)), self.retry_policy.max_backoff_seconds)
                if delay:
                    time.sleep(delay)
            except Exception as exc:
                # Configuration, contract, and unknown errors are not retried implicitly.
                if state.state(stage_id) == "running":
                    state.transition(stage_id, "failed", metadata={"attempt": attempts, "error_type": type(exc).__name__})
                if isinstance(exc, ComponentError):
                    raise
                raise ComponentError(f"Stage '{stage_id}' failed ({type(exc).__name__}).") from exc
