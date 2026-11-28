"""Stage-local Processing Units for the query_transformation family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _expand_synonyms(ports, config, ctx):
    from dataclasses import replace
    from rcag.stages.query.expansion import ExplicitSynonymExpander
    query = ports["query"]
    transformer = ExplicitSynonymExpander(config.get("rules", ""), config.get("max_expansions_per_term", 3))
    return {"query": replace(query, query=transformer.transform(query.query))}

def _keyword_query(ports, config, ctx):
    from dataclasses import replace
    from rcag.stages.query.expansion import KeywordQueryTransformer
    query = ports["query"]
    transformed = KeywordQueryTransformer().transform(query.query, config.get("max_terms", 12))
    return {"query": replace(query, query=transformed or query.query)}

def _decompose_query(ports, config, ctx):
    from rcag.stages.query.planning import decompose_query
    generator = getattr(ctx.rag, "generator", None) if ctx.rag is not None else None
    return {"queries": decompose_query(ports["query"], generator,
        max_queries=config.get("max_queries", 4), max_query_chars=config.get("max_query_chars", 500))}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_normalize_query_impl = _make_component_adapter('normalize-query', 'query_transformer', 'query', 'query')
def _component_normalize_query(ports, config, ctx):
    """Stage-local wrapper around the trusted normalize-query component adapter."""
    return _component_normalize_query_impl(ports, config, ctx)
