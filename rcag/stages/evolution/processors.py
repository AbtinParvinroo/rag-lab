"""Stage-local Processing Units for the evolution family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _abstain(ports, config, ctx):
    decision = ports["assessment"]
    if decision.get("status") == "supported_reference_ids":
        return {"answer": ports["answer"]}
    return {"answer": config.get("message", "Insufficient verifiable citations to answer reliably.")}
