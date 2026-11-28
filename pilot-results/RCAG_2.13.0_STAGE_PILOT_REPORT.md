# RCAG 2.13.0 — Reproducible Stage Pilot Report

- Generated (UTC): `2026-10-26T23:26:48.825855+00:00`
- Python: `3.13.5`
- Overall: **PASS_WITH_DECLARED_LIMITATIONS**

## Results

| Check | Methods/tests | Result |
|---|---:|---|
| `direct_methods` | 76 methods | BLOCKED_OPTIONAL_DEP: 3, PASS: 73 |
| `dag_methods` | 76 methods | PASS: 76 |
| `classic_methods` | 76 methods | PASS: 73, PASS_FIXTURED_OPTIONAL: 3 |
| `source_exports` | 76 methods | PASS: 76 |
| `connected_pipeline` | focused connected suite | 53 passed in 1.09s |
| `connected_pilot_script` | 8 pipeline runs | passed: 8, failed: 0 |
| `full_test_suite_separate_run` | full pytest suite | 416 passed, 2 skipped, 2 warnings in 28.62s |

## What this proves

- Direct method checks validate contracts and non-empty/structural output sanity for the positive mock fixtures. Three methods are explicitly blocked in direct mode because optional dependencies are absent.
- The connected pilot uses real local ingestion, parsing, cleaning, recursive chunking, feature-hashing embeddings, SQLite indexing/retrieval and orchestrators. The context-assembler collaborator and final generator are deterministic test doubles.
- The standalone pilot script checks 8 executions: DAG and classic APIs across `in_process`, `json`, `artifact`, and `auto` transport modes. Each run asserts evidence exists and the target fact is present in evidence/context/answer.
- The full test suite separately completed with 416 passed and 2 skipped; the skips are real FAISS/Qdrant integrations because those optional packages are absent.

## Pilot stage sequence

| Order | Stage | Method | Purpose |
|---:|---|---|---|
| 1 | `input` | `external` | Provide corpus directory |
| 2 | `ingestion` | `local-files` | Read the mock text file |
| 3 | `parsing` | `default` | Normalize parsed document representation |
| 4 | `cleaning` | `text-cleaner` | Apply NFKC normalization |
| 5 | `chunking` | `recursive` | Split into chunks (`chunk_size=300`, `overlap=0`) |
| 6 | `embedding` | `feature-hashing` | Produce 128-dimensional local vectors |
| 7 | `indexing` | `vector-batch` | Persist vectors in temporary SQLite index |
| 8 | `input` | `query` | Provide query fixture |
| 9 | `query_transformation` | `normalize-query` | Normalize query |
| 10 | `adapter` | `query-text` | Materialize query as Text |
| 11 | `retrieval` | `index-handle` | Retrieve from the created index |
| 12 | `context_assembly` | `rag` | Build context from retrieved evidence |
| 13 | `generation` | `rag` | Return deterministic test answer |

## What this does not prove

- A `PASS` for a method contract does not prove that its semantic output is optimal or factually correct for arbitrary data.
- `context_window/token-budget` (tiktoken), `embedding/sentence-transformers`, and `reranking/cross-encoder` were blocked in direct mode due to missing optional dependencies. Classic results for these are fixture-backed and not live integrations.
- This does not execute every possible producer/consumer pair; type-compatible candidates must be filtered by semantic preconditions.
- No claim is made for Windows, Docker Engine, live external providers, distributed Redis workers, or production-scale load/soak/chaos behavior.

## Re-run

```powershell
python tools/run_stage_pilot.py
```

The command writes individual JSON reports and logs under `pilot-results/`.
