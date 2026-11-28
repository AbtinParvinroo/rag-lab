# RCAG 2.7.0 — actual local test / release-gate report

## Environment
- Linux x86_64, kernel 6.18.44, Python CPython 3.13.5.
- `pytest -q -rs` and `coverage run --source=rcag -m pytest -q` executed locally.
- Baseline from original `RCAG_2.6.1_STABILIZED_COMPLETE.zip`: **111 passed, 2 skipped**.
- After 2.7 changes: **129 passed, 2 skipped, zero failed** (two multiprocessing-fork deprecation warnings).
- Two skips are FAISS (`faiss-cpu`) and Qdrant (`qdrant-client`) integration tests, both optional deps missing.
- Coverage (after adding tests): calculated from coverage report; see `RELEASE_VERIFICATION_270.md`.

## Additional tests
- Explicit-port YAML compilation, topological execution, branch/merge, invalid
  dependency/cycle/port/duplicate inputs, deterministic fingerprint, concurrent pure stages.
- Graph cancellation, output status, transient-only bounded retries, failure blocking,
  and per-stage timings.
- DAG artifact creation, inspection, execution and deliberate file tampering.
- Primary RAG Query -> Retrieval -> Context -> Generator through compiled GraphRuntime.
- Persisted graph relation evidence, dedup, exact entity matching, bounded traversal,
  graph/text result merging, source provenance and load/reload.
- Persisted parent/sibling hierarchy metadata, bounded parent expansion,
  malformed parent references, tampered evidence and configuration mismatch.
- Agent success/permission denial/invalid arguments/step limit/cancellation/
  deadline with deterministic planner and trusted fake tools; Agent as DAG stage.
- Dataset fingerprint equality, comparison, deterministic citation checks,
  output report files and mismatched-dataset rejection.

## Installation / artifact verification
- Wheel fresh isolated virtual environment: installed without dependencies; lowercase
  and uppercase imports, Hybrid SQLite/TF-IDF indexing and retrieval verified.
- Source Distribution fresh virtual environment: initial build FAILED because no
  setuptools in offline environment; installing locally available setuptools
  78.1.1 then reattempting without build isolation SUCCEEDED.
- Schema-2 compiled artifact built, integrity inspected and executed in both
  source and isolated wheel environment.
- Schema-1 compiled artifact built and indexing executed in isolated wheel environment.
- Dependencies: YAML compilation requires separately installed PyYAML; direct
  execution of precompiled schema-2 plans uses JSON and does not import PyYAML.
- Windows, Docker and GitHub Actions not run in this environment.

**Not certified for general production**. See `docs/SUPPORT_MATRIX_270.md`.
