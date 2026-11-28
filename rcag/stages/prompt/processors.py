"""Stage-local Processing Units for the prompt family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _prompt(ports, config, ctx):
    """Safe substitution: never parse or evaluate Python or YAML expressions."""
    template = config.get("template", "Use only this evidence:\n{context}\n\nQuestion: {query}\nCite sources with [cite:CHUNK_ID].")
    if any(x not in ("query", "context") for x in re.findall(r"(?<!{){([a-zA-Z_][a-zA-Z0-9_]*)}(?!})", template)):
        raise ConfigurationError(f"Stage '{ctx.stage_id}': template has unsupported parameters")
    if len(template) > 20_000:
        raise ConfigurationError("Prompt template exceeds 20000 characters")
    # No .format: untrusted braces embedded in query/context must be literals.
    return {"prompt": re.sub(r"(?<!{){(query|context)}(?!})",
          lambda m: ports["query"] if m.group(1) == "query" else ports["context"]["text"], template)}
