"""Explicit, loss-aware adapters between stable Stage IO contracts."""
from __future__ import annotations
from rcag.core import ConfigurationError

def _query_text(ports, config, ctx):
    query = ports["query"]
    return {"value": query.query}

def _retrieval_batch(ports, config, ctx):
    from rcag.contracts.stage_io import RetrievalBatch, QueryInput
    query, evidence = ports["query"], ports["evidence"]
    if not isinstance(query, QueryInput):
        raise ConfigurationError("retrieval-batch adapter requires QueryInput")
    if not isinstance(evidence, (tuple, list)):
        raise ConfigurationError("retrieval-batch adapter requires an Evidence sequence")
    # Evidence is validated by the port contract; keep its order and provenance.
    return {"items": RetrievalBatch(query.query, tuple(evidence))}

def _generation_text(ports, config, ctx):
    from rcag.contracts.stage_io import GenerationOutput
    result = ports["result"]
    if not isinstance(result, GenerationOutput):
        raise ConfigurationError("generation-text adapter requires GenerationOutput")
    return {"text": result.text}
