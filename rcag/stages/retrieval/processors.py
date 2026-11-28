"""Stage-local Processing Units for the retrieval family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _retrieve_from_handle(ports, config, ctx):
    if ctx.index_registry is None or not ctx.owner_id:
        raise ConfigurationError('Retrieval from handle requires trusted owner and IndexRegistry')
    accessor = ctx.index_registry.resolve(ports['handle'], owner=ctx.owner_id)
    return {'evidence': accessor.retrieve(ports['query'])}

def _retrieve(ports, config, ctx):
    if ctx.rag is None:
        raise ConfigurationError("RAG retrieval stage requires an injected indexed RAGPipeline")
    return {"evidence": ctx.rag.retrieve(ports["query"])}

def _rrf_fusion(ports, config, ctx):
    from rcag.stages.retrieval.advanced import reciprocal_rank_fusion
    return {"evidence": reciprocal_rank_fusion(ports["dense"], ports["sparse"],
            rrf_k=config.get("rrf_k", 60), top_k=config.get("top_k", 10))}

def _score_threshold(ports, config, ctx):
    from rcag.stages.retrieval.advanced import score_threshold
    return {"evidence": score_threshold(ports["evidence"], min_score=config.get("min_score", 0.0), top_k=config.get("top_k", 10))}

def _bm25_retrieve(ports, config, ctx):
    if ctx.rag is None or getattr(ctx.rag, "sparse_index", None) is None:
        raise ConfigurationError("BM25 retrieval requires an indexed RAGPipeline with an active sparse index")
    query = ports["query"]
    top_k = config.get("top_k", 10)
    if type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ConfigurationError("BM25 top_k must be in 1..1000")
    metadata_filter = getattr(getattr(ctx.rag, "config", None), "metadata_filter", None)
    return {"evidence": ctx.rag.sparse_index.search(query, top_k=top_k, metadata_filter=metadata_filter)}

def _multi_query_retrieval(ports, config, ctx):
    from rcag.stages.retrieval.multi_query import retrieve_multi_query
    rag = ctx.rag
    if rag is None:
        raise ConfigurationError("multi-query retrieval requires an indexed RAGPipeline")
    return {"evidence": retrieve_multi_query(rag, ports["queries"],
        top_k=config.get("top_k", 10), rrf_k=config.get("rrf_k", 60))}

def _hyde_retrieve(ports, config, ctx):
    from rcag.stages.retrieval.hyde import retrieve_hyde
    return {"evidence": retrieve_hyde(ctx.rag, ports["query"],
        top_k=config.get("top_k", 10), rrf_k=config.get("rrf_k", 60),
        include_original=config.get("include_original", True),
        max_hypothetical_chars=config.get("max_hypothetical_chars", 4000))}
