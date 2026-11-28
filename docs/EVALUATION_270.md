# Reproducible evaluation v2.7.0

`run_dataset_evaluation(retriever, dataset, top_k=5)` uses a JSON dataset with
`schema_version:1`, optional version, and cases with id, query, relevant_ids.
It delegates to the already tested Precision@k / Recall@k / MRR / nDCG
retrieval evaluator, records dataset SHA-256, per-query timings and optional
tracemalloc peak (NOT RSS). `compare_experiments` rejects mismatched datasets
and top_k. `write_evaluation` creates actual JSON and Markdown reports.

`evaluate_evidence(answer, citations, retrieved, reference_answer=...)`
checks citation *membership*, availability of provenance/source text, and
optional token overlap. These are transparent heuristics, **not proof of
factuality or logical entailment**. No LLM-as-judge provider is bundled.
