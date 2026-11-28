"""Composable retrieval primitives with explicit scoring semantics."""
from __future__ import annotations
import math
from dataclasses import replace
from rcag.core import ConfigurationError, ComponentError, RetrievedChunk


def reciprocal_rank_fusion(dense, sparse, *, rrf_k: int = 60, top_k: int = 10):
    if type(rrf_k) is not int or rrf_k < 1 or type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ConfigurationError("rrf_k must be positive and top_k must be in 1..1000")
    if not isinstance(dense, (list, tuple)) or not isinstance(sparse, (list, tuple)):
        raise ComponentError("RRF inputs must be sequences")
    if not all(isinstance(x, RetrievedChunk) for x in (*dense, *sparse)):
        raise ComponentError("RRF requires RetrievedChunk objects")
    scores, items = {}, {}
    for ranking in (dense, sparse):
        seen_in_ranking = set()
        rank = 0
        for item in ranking:
            if item.chunk_id in seen_in_ranking: continue
            seen_in_ranking.add(item.chunk_id); rank += 1
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            items[item.chunk_id] = item
    ids = sorted(scores, key=lambda cid: (-scores[cid], cid))[:top_k]
    return [replace(items[cid], score=scores[cid], metadata={**items[cid].metadata, "rcag_fusion": "rrf"}) for cid in ids]


def score_threshold(items, *, min_score: float = 0.0, top_k: int = 10):
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not math.isfinite(min_score):
        raise ConfigurationError("min_score must be finite numeric")
    if type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ConfigurationError("top_k must be in 1..1000")
    if not isinstance(items, (list, tuple)) or not all(isinstance(x, RetrievedChunk) for x in items):
        raise ComponentError("score threshold requires RetrievedChunk objects")
    # Scores from different retrievers are not calibrated; caller must choose threshold per backend.
    return [item for item in items if math.isfinite(float(item.score)) and item.score >= min_score][:top_k]


def source_diverse(items, *, top_k: int = 10):
    if type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ConfigurationError("top_k must be in 1..1000")
    if not isinstance(items, (list, tuple)) or not all(isinstance(x, RetrievedChunk) for x in items):
        raise ComponentError("source-diverse selection requires RetrievedChunk objects")
    # Round-robin source buckets preserve incoming ranking within each source.
    buckets, source_order = {}, []
    seen = set()
    for item in items:
        if item.chunk_id in seen: continue
        seen.add(item.chunk_id)
        source = item.source or str(item.metadata.get("source", "")) or "unknown"
        if source not in buckets: buckets[source] = []; source_order.append(source)
        buckets[source].append(item)
    out = []
    while len(out) < top_k:
        added = False
        for source in source_order:
            if buckets[source]: out.append(buckets[source].pop(0)); added = True
            if len(out) >= top_k: break
        if not added: break
    return out
