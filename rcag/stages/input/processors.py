"""Stage-local Processing Units for the input family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _external(ports, config, ctx):
    key = config["key"]
    if key not in ctx.inputs:
        raise ConfigurationError(f"Stage '{ctx.stage_id}': missing external input '{key}'")
    return {"value": ctx.inputs[key]}


def _query_input(ports, config, ctx):
    """Build the typed query contract from a named external input."""
    from rcag.contracts.stage_io import QueryInput
    key = config.get("key", "query")
    if key not in ctx.inputs:
        raise ConfigurationError(f"Stage '{ctx.stage_id}': missing external query input '{key}'")
    value = ctx.inputs[key]
    if isinstance(value, QueryInput):
        # Preserve explicit caller choices unless top_k is explicitly configured.
        if "top_k" not in config:
            return {"query": value}
        from dataclasses import replace
        return {"query": replace(value, top_k=config["top_k"])}
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"Stage '{ctx.stage_id}': external query '{key}' must be a non-empty string or QueryInput")
    return {"query": QueryInput(value, top_k=config.get("top_k", 5))}


def _index_handle_input(ports, config, ctx):
    from rcag.index_handles import IndexHandle
    key = config["key"]
    if key not in ctx.inputs:
        raise ConfigurationError(f"Stage '{ctx.stage_id}': missing external index handle '{key}'")
    value = ctx.inputs[key]
    if not isinstance(value, IndexHandle):
        raise ConfigurationError(f"Stage '{ctx.stage_id}': external input '{key}' must be an IndexHandle")
    return {"handle": value}


def _typed_input(ports, config, ctx):
    """Return a named runtime value; the catalog's output contract validates its type."""
    key = config["key"]
    if key not in ctx.inputs:
        raise ConfigurationError(f"Stage '{ctx.stage_id}': missing external input '{key}'")
    return {"value": ctx.inputs[key]}
