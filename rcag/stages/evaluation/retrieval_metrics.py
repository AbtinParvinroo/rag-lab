"""Deterministic IR metrics for ranked chunk IDs against relevant IDs."""
from __future__ import annotations
import math
from rcag.core import ConfigurationError, ComponentError


def retrieval_metrics(value: dict, *, k: int = 10) -> dict:
    retrieved, relevant = value.get("retrieved_ids"), value.get("relevant_ids")
    if not isinstance(retrieved, list) or not isinstance(relevant, list) or any(not isinstance(x, str) for x in retrieved + relevant):
        raise ComponentError("retrieval-metrics requires string lists 'retrieved_ids' and 'relevant_ids'")
    if type(k) is not int or not 1 <= k <= 1000:
        raise ConfigurationError("k must be in 1..1000")
    relevant_set = set(relevant)
    # A chunk can contribute at most once to a ranked list; duplicates from
    # faulty fusion must not inflate Precision or nDCG.
    retrieved_unique = list(dict.fromkeys(retrieved))
    retrieved_k = retrieved_unique[:k]
    hits = [int(item in relevant_set) for item in retrieved_k]
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant_set) if relevant_set else 0.0
    mrr = next((1.0 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0)
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return {"k": k, "precision_at_k": precision, "recall_at_k": recall, "mrr_at_k": mrr,
            "ndcg_at_k": dcg / idcg if idcg else 0.0, "relevant_count": len(relevant_set),
            "retrieved_count": len(retrieved_k), "metric_semantics": "unique ranked IDs against a set of relevant IDs; duplicate retrieved IDs are removed"}
