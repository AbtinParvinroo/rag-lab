# RCAG 2.9.0 — Architecture Refactor and New Methods

## Scope

This refactor keeps the trusted Catalog/Processor dispatch model and legacy imports while moving Stage/Method IO and configuration declarations into stage-local schema files:

- `rcag/stages/<stage_type>/schema.json` is authoritative for that stage family.
- `rcag/contracts/builtin_stage_methods.json` remains a compatibility snapshot for existing tools and source exporters.
- `load_builtin_definitions()` checks that the snapshot and stage-local schemas match exactly and fails closed on drift.
- Stage-local schemas describe input/output contract names, config types, required values, concurrency safety, optional dependencies and capability/quality metadata. Rich runtime data types remain defined centrally in `rcag/contracts/stage_io.py` and `rcag/contracts/dynamic.py`.

No executable Python is loaded from schema files or YAML. All processors still have to be explicitly registered in the trusted processor table.

## New Stage/Method definitions

### `tree/raptor`

Inputs: `documents: DocumentBatch`; output: `chunks: ChunkBatch`.

Builds leaf chunks and recursively clustered summary nodes. It requires an injected embedder. When a trusted generator is available, summary nodes use bounded abstractive prompts; otherwise they use a deterministic extractive heuristic unless `require_abstractive: true` is set.

Configuration defaults: `chunk_size=900`, `overlap=100`, `max_cluster_size=4`, `max_depth=4`, `summary_max_chars=1200`, `require_abstractive=false`.

This is a **RAPTOR-style implementation**, not a claim of exact reproduction of the research implementation or its benchmark results. Summary-node offsets denote an enclosing source span, not offsets into the generated summary. Every summary node includes child IDs, leaf provenance and its summary mode in metadata. Benchmark tree integrity, retrieval recall, summary quality, latency and cost on the target corpus before using it in production.

### `graph/extract-triples`

Inputs: `documents: DocumentBatch`; output: `graph: JsonObject`.

Uses an injected trusted generator to extract explicit `(subject, predicate, object)` triples from bounded document content. The response must be valid JSON. Edges preserve source document IDs. Per-document character limits and a global triple limit bound cost and output size.

Extracted edges are **model-generated hypotheses, not verified facts**. Keep the provenance, evaluate triple precision/recall against labeled data, and verify high-impact relationships before treating them as authoritative.

### `graph/query-paths`

Inputs: `graph: JsonObject`, `query: Text`; output: `paths: JsonObject`.

Matches query terms to known graph entities and uses bounded breadth-first traversal. `max_depth`, `max_branching`, `max_paths` and `direction` are bounded/configurable. Returned paths include entity labels, relation labels and provenance document IDs. This is a graph construction/traversal primitive, not a complete Microsoft GraphRAG implementation or a global community-summary pipeline.

### `retrieval/hyde`

Input: `query: Text`; output: `evidence: Evidence`.

Generates a bounded hypothetical passage using the injected trusted generator, retrieves against that passage, and optionally retrieves against the original query too. When `include_original=true`, both ranked lists are fused with RRF. This increases inference and retrieval cost and is not guaranteed to improve recall; compare against dense and hybrid baselines on the same query set.

Configuration defaults: `top_k=10`, `rrf_k=60`, `include_original=true`, `max_hypothetical_chars=4000`.

### `evaluation/rag-proxies`

Inputs: `query: Text`, `answer: Text`, `context: Text`; output: `metrics: JsonObject`.

Returns deterministic lexical-overlap proxies for context relevance, answer relevance and answer/context overlap. It intentionally does **not** claim semantic relevance, entailment, faithfulness or factual correctness. Use it for inexpensive smoke tests and pair it with labeled datasets, claim-level verification and/or an evaluated judge model.

## Source ZIP monitoring and editable schemas

The source exporter now accepts both legacy component IDs (such as `recursive`) and Stage/Method IDs (such as `evaluation/rag-proxies`). For a Stage/Method export it includes the editable RCAG Python source package, the selected stage-family schema, the compatibility catalog, method contracts and a `schemas/monitoring_policy.json` policy. The generated `create_stage_processor()` validates input/output ports and config against the trusted Catalog before invoking the registered processor. The exported `wiring.py` uses `monitoring_enabled=False` by default. A user can explicitly opt in with `monitoring_enabled=True`, or provide a trusted custom logger.

When opted in, events are written to `rcag_execution.jsonl`, `rcag_logs/stages/<safe-stage-id>.jsonl` and `rcag_logs/algorithms/<safe-method-id>.jsonl`. IDs are sanitized before becoming filenames. The log allow-list excludes document and prompt bodies, and all destinations receive the same event timestamp/trace fields. These are local JSONL files; rotation, cross-process aggregation, remote export and dashboards still require an operational logging collector. Monitoring is not silently enabled in an independent ZIP.

## Existing method correction

`DenseRetrievalStrategy` now validates candidate types and bounds and deduplicates repeated chunk IDs. `HybridRetrievalStrategy` now validates candidate bounds and counts each chunk ID at most once per dense/sparse ranking before RRF scoring. This prevents duplicate rows returned by a faulty provider from artificially increasing a candidate's fusion score. Candidate-pool return semantics are retained for downstream reranking.

## Quick checks

```bash
python -m pytest -q -rs
python -m compileall -q rcag RCAG
python -m rcag.cli --help
python -m rcag.cli oracle-catalog --output stage-catalog.json
```

The full suite uses fake model providers for deterministic tests. Those tests prove adapter/contract behavior, not live provider quality, cost or service availability.
