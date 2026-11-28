# Agent security and limitations

`BoundedAgent(planner, ToolExecutor(...), permissions={'permission'}, max_steps=5)`
uses a caller-supplied trusted planner returning `AgentAction(kind='tool',...)`
or `AgentAction(kind='finish',answer='...')`. Tools must separately be registered
with validated argument schemas and permission requirements. No tools are
available by default. No arbitrary shell/exec access, no implicit retries of
non-idempotent actions.

Status values: succeeded, failed, cancelled, timed_out, step_limit. Observations
record individual tool results or sanitized error descriptions, step number and
measured elapsed time. Stage integration is enabled by passing `agent=` to
`GraphRuntime` or `PipelineRunner.run`. ToolExecutor enforces per-tool timeouts;
its thread mode cannot terminate a handler still running after timeout. The
synchronous planner is trusted and cannot be preempted while blocked; deadlines
are checked before each step and after each planner return (including before accepting a finish action); these checks are not a hard process termination guarantee. A failing/cancelled/timed-out AgentResult causes its DAG stage to fail, not succeed.
