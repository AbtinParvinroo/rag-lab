"""Stage-local Processing Units for the agent family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _agent(ports, config, ctx):
    if ctx.agent is None:
        raise ConfigurationError("Agent stage requires a trusted injected BoundedAgent")
    result = ctx.agent.run(ports["task"], cancel_event=ctx.cancel_event)
    if result.status != "succeeded":
        raise ComponentError(f"Stage '{ctx.stage_id}': Agent status {result.status}: {result.error}")
    return {"result": result}
