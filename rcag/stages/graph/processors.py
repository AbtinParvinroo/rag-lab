"""Stage-local Processing Units for the graph family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _graph_extract(ports, config, ctx):
    from rcag.stages.graph.extraction import extract_graph
    generator = getattr(ctx.rag, "generator", None) if ctx.rag is not None else None
    result = extract_graph(ports["documents"].documents, generator,
        max_documents=config.get("max_documents", 32),
        max_document_chars=config.get("max_document_chars", 12000),
        max_triples=config.get("max_triples", 500))
    return {"graph": result}

def _graph_query_paths(ports, config, ctx):
    from rcag.stages.graph.extraction import query_graph_paths
    return {"paths": query_graph_paths(ports["graph"], ports["query"],
        max_depth=config.get("max_depth", 2), max_branching=config.get("max_branching", 25),
        max_paths=config.get("max_paths", 100), direction=config.get("direction", "both"))}
