"""Dataset-based deterministic retrieval/evidence evaluation and comparisons.

Citation membership and token coverage are *not* factual entailment checks.
Runs contain real measured latency and optionally traced Python memory; missing
reference answers and evidence judgments are explicitly reported as unavailable.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
from rcag.core import ConfigurationError
from rcag.evaluation import run_retrieval_experiment

def fingerprint(dataset):
    return hashlib.sha256(json.dumps(dataset, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def _tokens(text):
    return set(re.findall(r"\w+", text.casefold()))

def evaluate_evidence(answer, citations, evidence, *, reference_answer=None):
    """Deterministic membership/provenance inspection and token-overlap heuristic."""
    if not isinstance(answer, str) or not isinstance(citations, (list, tuple)) or not isinstance(evidence, (list, tuple)):
        raise ConfigurationError("Invalid answer/citations/evidence payload")
    ids = {c.chunk_id for c in evidence}
    source_valid = {c.chunk_id for c in evidence if c.doc_id and c.source and c.text}
    provided = list(dict.fromkeys(citations))
    if not all(isinstance(c, str) and c for c in provided):
        raise ConfigurationError("Citations must be non-empty chunk ID strings")
    known = [c for c in provided if c in ids]
    return {"citations_total": len(provided), "citation_membership_rate": len(known) / len(provided) if provided else None,
            "provenance_valid_rate": len([c for c in known if c in source_valid]) / len(known) if known else None,
            "inspectable_citations": sorted(set(known) & source_valid),
            "unknown_citations": sorted(set(provided) - ids),
            "reference_token_recall": (len(_tokens(answer) & _tokens(reference_answer)) / len(_tokens(reference_answer))
                if reference_answer and _tokens(reference_answer) else None),
            "method": "identifier membership and token overlap; NOT semantic entailment"}

def run_dataset_evaluation(retriever, dataset, *, top_k=5, experiment_id="evaluation", measure_memory=False):
    if not isinstance(dataset, dict) or dataset.get("schema_version") != 1 or not isinstance(dataset.get("cases"), list) or not dataset["cases"]:
        raise ConfigurationError("Dataset needs schema_version=1 and nonempty cases")
    cases = dataset["cases"]
    ids = [c.get("id") for c in cases if isinstance(c, dict)]
    if len(ids) != len(cases) or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ConfigurationError("Dataset cases require unique nonempty IDs")
    for c in cases:
        if not isinstance(c.get("query"), str) or not c["query"].strip() or not isinstance(c.get("relevant_ids"), list):
            raise ConfigurationError("Each case needs query and relevant_ids list")
    queries = {c["id"]: c["query"] for c in cases}
    labels = {c["id"]: c["relevant_ids"] for c in cases}
    base = run_retrieval_experiment(retriever, queries, labels, top_k, experiment_id, measure_memory)
    base["dataset_version"] = dataset.get("version", "unspecified")
    base["dataset_fingerprint"] = fingerprint(dataset)
    base["evaluation_scope"] = "retrieval only; no answer factuality guarantee"
    return base

def compare_experiments(baseline, candidate):
    if baseline.get("dataset_fingerprint") != candidate.get("dataset_fingerprint") or baseline.get("top_k") != candidate.get("top_k"):
        raise ConfigurationError("Experiment comparison requires matching dataset fingerprint and top_k")
    metrics = ("precision_at_k", "recall_at_k", "reciprocal_rank", "ndcg_at_k", "mean_duration_seconds")
    return {"dataset_fingerprint": baseline["dataset_fingerprint"], "top_k": baseline["top_k"],
            "baseline": baseline.get("experiment_id"), "candidate": candidate.get("experiment_id"),
            "changes": {k: {"baseline": baseline["summary"][k], "candidate": candidate["summary"][k],
                "delta": candidate["summary"][k] - baseline["summary"][k]} for k in metrics},
            "note": "Latency is uncontrolled unless execution conditions are comparable; deltas are measured, not projected."}

def write_evaluation(report, output_dir):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / 'evaluation.json').write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, default=str)+'\n')
    lines = ['# RCAG evaluation', '', f"Experiment: {report['experiment_id']}",
             f"Dataset SHA-256: `{report['dataset_fingerprint']}`", f"Status: {report['status']}", '',
             '| Metric | Measured value |', '|---|---:|']
    lines.extend(f'| {k} | {v:.6f} |' for k, v in report['summary'].items())
    lines.extend(['', 'Citation membership and token overlap do not prove factual correctness.'])
    (output / 'evaluation.md').write_text('\n'.join(lines)+'\n')
    return (output / 'evaluation.json', output / 'evaluation.md')
