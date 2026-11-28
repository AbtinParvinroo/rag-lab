"""Bounded multi-query retrieval and reciprocal-rank fusion."""
from __future__ import annotations
from dataclasses import replace
from rcag.core import ConfigurationError, ComponentError


def retrieve_multi_query(rag, value: dict, *, top_k: int = 10, rrf_k: int = 60):
    if not callable(getattr(rag, "retrieve", None)):
        raise ConfigurationError("multi-query retrieval requires an indexed RAGPipeline")
    queries = value.get("queries") if isinstance(value, dict) else None
    if not isinstance(queries, list) or not queries or len(queries) > 8 or any(not isinstance(q, str) or not q.strip() for q in queries):
        raise ComponentError("multi-query retrieval requires 1..8 non-empty queries")
    queries = list(dict.fromkeys(" ".join(q.split()) for q in queries))
    if not queries: raise ComponentError("multi-query retrieval has no usable queries")
    if type(top_k) is not int or not 1 <= top_k <= 100: raise ConfigurationError("top_k must be in 1..100")
    if type(rrf_k) is not int or rrf_k < 1: raise ConfigurationError("rrf_k must be positive")
    rankings = [rag.retrieve(query) for query in queries]
    scores, objects = {}, {}
    for ranking in rankings:
        seen, rank = set(), 0
        for item in ranking:
            if item.chunk_id in seen: continue
            seen.add(item.chunk_id); rank += 1
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            objects[item.chunk_id] = item
    return [replace(objects[cid], score=scores[cid], metadata={**objects[cid].metadata,
            "rcag_fusion": "multi_query_rrf", "query_count": len(queries)})
            for cid in sorted(scores, key=lambda key: (-scores[key], key))[:top_k]]
