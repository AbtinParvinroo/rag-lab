"""Stage-local Processing Units for the merge family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _merge(ports, config, ctx):
    return {"value": ports["left"] + config.get("separator", " ") + ports["right"]}

def _json_merge(ports, config, ctx):
    collision = config.get("on_conflict", "error")
    if collision not in ("error", "left", "right"):
        raise ConfigurationError("on_conflict must be error, left or right")
    left, right = ports["left"], ports["right"]
    intersection = left.keys() & right.keys()
    if intersection and collision == "error":
        raise ComponentError(f"Stage '{ctx.stage_id}': conflicting JSON keys {sorted(intersection)}")
    if collision == "left":
        return {"value": {**right, **left}}
    return {"value": {**left, **right}}
