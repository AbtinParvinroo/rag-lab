"""Stage-local Processing Units for the reranking family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _mmr(ports, config, ctx):
    """Model-embedding MMR: query relevance vs cosine similarity to selected chunks.

    Requires an injected, already-fitted embedder. Never silently swaps in a
    lexical approximation. O(K * N * D) after embeddings are computed.
    """
    import math
    from rcag.core import RetrievedChunk
    items = list(ports['evidence'])
    lam = config.get('relevance_weight', 0.7)
    top_k = config.get('top_k', 5)
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not (0 <= lam <= 1):
        raise ConfigurationError('MMR relevance_weight must be between 0 and 1')
    if type(top_k) is not int or top_k < 1 or top_k > 100:
        raise ConfigurationError('MMR top_k must be in 1..100')
    if ctx.rag is None or not callable(getattr(ctx.rag.embedder, 'embed_batch', None)):
        raise ConfigurationError('MMR requires a trusted injected RAGPipeline embedder')
    if not items:
        return {'evidence': []}
    if not all(isinstance(v, RetrievedChunk) for v in items):
        raise ComponentError('MMR requires RetrievedChunk evidence')
    vectors = ctx.rag.embedder.embed_batch([ports['query']] + [v.text for v in items])
    if len(vectors) != len(items)+1:
        raise ComponentError('MMR embedder output count mismatch')
    dim=len(vectors[0])
    if not dim or any(len(v)!=dim for v in vectors):
        raise ComponentError('MMR embedder returned inconsistent vectors')
    def cosine(a,b):
        dot=sum(x*y for x,y in zip(a,b))
        norm_a=math.sqrt(sum(x*x for x in a)); norm_b=math.sqrt(sum(x*x for x in b))
        return dot/(norm_a*norm_b) if norm_a and norm_b else 0.0
    if any(not isinstance(x,(int,float)) or not math.isfinite(x) for vec in vectors for x in vec):
        raise ComponentError('MMR embedder returned nonfinite values')
    query_vec, candidates = vectors[0],vectors[1:]
    # Stable deduplication; source scores remain unchanged for provenance.
    unique=[]; seen=set()
    for i,item in enumerate(items):
        if item.chunk_id not in seen:
            seen.add(item.chunk_id);unique.append(i)
    selected=[]
    relevance = {i: cosine(query_vec, candidates[i]) for i in unique}
    # Maintain each candidate's strongest similarity to an already-selected
    # result incrementally; avoids repeated pairwise evaluation per iteration.
    redundancy = {i: 0.0 for i in unique}
    while unique and len(selected) < top_k:
        best = max(unique, key=lambda i: (lam*relevance[i] - (1-lam)*redundancy[i],
                                          items[i].score, items[i].chunk_id))
        selected.append(best)
        unique.remove(best)
        for i in unique:
            redundancy[i] = max(redundancy[i], cosine(candidates[i], candidates[best]))
    return {'evidence':[items[i] for i in selected]}

def _rerank(ports, config, ctx):
    from rcag.retrieval import LexicalReranker
    items = LexicalReranker(
        query_weight=config.get("query_weight", 1.0),
        k1=config.get("k1", 1.5),
        b=config.get("b", 0.75),
    ).rerank(ports["query"], ports["evidence"])
    return {"evidence": items}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_cross_encoder_impl = _make_component_adapter('cross-encoder', 'reranker', 'items', 'items')
def _component_cross_encoder(ports, config, ctx):
    """Stage-local wrapper around the trusted cross-encoder component adapter."""
    return _component_cross_encoder_impl(ports, config, ctx)
