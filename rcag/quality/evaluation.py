import math


def _unique_relevance_at_k(retrieved_ids, relevant_ids, k):
    """Binary gains for first relevant occurrence, keeping rank slots intact.

    Repeated document IDs cannot contribute additional precision, recall, or DCG.
    Duplicate positions still occupy rank slots rather than disappearing.
    """
    relevant = set(relevant_ids)
    seen = set()
    gains = []
    for item in retrieved_ids[:k]:
        gain = item in relevant and item not in seen
        seen.add(item)
        gains.append(bool(gain))
    return relevant, gains

def precision_at_k(retrieved_ids, relevant_ids, k):
    if k < 1:
        raise ValueError("k must be positive.")
    _, gains = _unique_relevance_at_k(retrieved_ids, relevant_ids, k)
    return sum(gains) / k

def recall_at_k(retrieved_ids, relevant_ids, k):
    if k < 1:
        raise ValueError("k must be positive.")
    relevant, gains = _unique_relevance_at_k(retrieved_ids, relevant_ids, k)
    if not relevant:
        return 0.0
    return sum(gains) / len(relevant)

def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, 1):
        if item in relevant:
            return 1.0 / rank
    return 0.0

def ndcg_at_k(retrieved_ids, relevant_ids, k):
    if k < 1:
        raise ValueError("k must be positive.")
    relevant, gains = _unique_relevance_at_k(retrieved_ids, relevant_ids, k)
    dcg = sum((1.0 / math.log2(rank + 1)) for rank, gain in enumerate(gains, 1) if gain)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def run_retrieval_experiment(retriever, queries, ground_truth, top_k=5, experiment_id="retrieval-experiment", measure_memory=False, continue_on_error=True):
    """Run a reproducible deterministic retrieval evaluation and return a JSON-safe report.

    ``queries`` maps stable query IDs to query strings; ``ground_truth`` maps the same
    IDs to iterable relevant chunk/document IDs. The retriever is a trusted callable
    accepting a query string and returning IDs or objects with ``chunk_id``.
    Memory figures, when enabled, are Python-traced peak allocations, not process RSS.
    """
    import hashlib
    import json
    import platform
    import sys
    import time
    import tracemalloc
    import uuid

    if not callable(retriever):
        raise ValueError("retriever must be callable.")
    if not isinstance(queries, dict) or not queries or not all(isinstance(key, str) and key and isinstance(value, str) and value.strip() for key, value in queries.items()):
        raise ValueError("queries must map non-empty string IDs to non-empty query strings.")
    if not isinstance(ground_truth, dict) or set(queries) != set(ground_truth):
        raise ValueError("ground_truth must provide exactly one relevant-ID collection for each query ID.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if not isinstance(continue_on_error, bool) or not isinstance(measure_memory, bool):
        raise ValueError("continue_on_error and measure_memory must be booleans.")

    was_tracing = tracemalloc.is_tracing()
    if measure_memory and not was_tracing:
        tracemalloc.start()
    normalized_truth = {}
    for query_id, relevant in ground_truth.items():
        if not isinstance(relevant, (list, tuple, set, frozenset)) or not all(isinstance(item, str) and item for item in relevant):
            if measure_memory and not was_tracing and tracemalloc.is_tracing():
                tracemalloc.stop()
            raise ValueError(f"ground_truth[{query_id!r}] must contain non-empty string IDs.")
        normalized_truth[query_id] = sorted(set(relevant))
    dataset_fingerprint_payload = json.dumps({"queries": {key: hashlib.sha256(queries[key].encode("utf-8")).hexdigest() for key in sorted(queries)}, "ground_truth": normalized_truth}, sort_keys=True, separators=(",", ":"))
    dataset_sha256 = hashlib.sha256(dataset_fingerprint_payload.encode("utf-8")).hexdigest()
    per_query = []
    errors = []
    for query_id in sorted(queries):
        query = queries[query_id]
        relevant = normalized_truth[query_id]
        started = time.perf_counter()
        if measure_memory and tracemalloc.is_tracing():
            tracemalloc.reset_peak()
        try:
            result = retriever(query)
            retrieved_ids = [item if isinstance(item, str) else getattr(item, "chunk_id", None) for item in result]
            if any(not isinstance(item, str) or not item for item in retrieved_ids):
                raise ValueError("retriever results must be IDs or objects with non-empty chunk_id values.")
            duration = time.perf_counter() - started
            record = {
                "query_id": query_id,
                "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                "retrieved_count": len(retrieved_ids),
                "precision_at_k": precision_at_k(retrieved_ids, relevant, top_k),
                "recall_at_k": recall_at_k(retrieved_ids, relevant, top_k),
                "reciprocal_rank": reciprocal_rank(retrieved_ids, relevant),
                "ndcg_at_k": ndcg_at_k(retrieved_ids, relevant, top_k),
                "duration_seconds": duration,
            }
            if measure_memory and tracemalloc.is_tracing():
                record["tracemalloc_peak_bytes"] = tracemalloc.get_traced_memory()[1]
            per_query.append(record)
        except Exception as exc:
            errors.append({"query_id": query_id, "error_type": type(exc).__name__, "error": str(exc)})
            if not continue_on_error:
                if measure_memory and not was_tracing and tracemalloc.is_tracing():
                    tracemalloc.stop()
                raise
    if measure_memory and not was_tracing and tracemalloc.is_tracing():
        tracemalloc.stop()

    metric_names = ("precision_at_k", "recall_at_k", "reciprocal_rank", "ndcg_at_k")
    summary = {name: (sum(row[name] for row in per_query) / len(per_query) if per_query else 0.0) for name in metric_names}
    summary["mean_duration_seconds"] = (sum(row["duration_seconds"] for row in per_query) / len(per_query) if per_query else 0.0)
    return {
        "schema_version": 1,
        "experiment_id": str(experiment_id),
        "run_id": uuid.uuid4().hex,
        "status": "partial" if errors else "succeeded",
        "environment": {"python": platform.python_version(), "implementation": platform.python_implementation(), "platform": platform.platform()},
        "top_k": top_k,
        "dataset_sha256": dataset_sha256,
        "query_count": len(queries),
        "completed_count": len(per_query),
        "failed_count": len(errors),
        "memory_method": "tracemalloc peak allocation; not process RSS" if measure_memory else None,
        "summary": summary,
        "per_query": per_query,
        "errors": errors,
    }
