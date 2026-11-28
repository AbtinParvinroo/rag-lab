"""Stage-local Processing Units for the transform family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _normalize(ports, config, ctx):
    return {"value": " ".join(ports["text"].split())}

def _prefix(ports, config, ctx):
    return {"value": config.get("prefix", "") + ports["text"]}
