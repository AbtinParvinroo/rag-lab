# RCAG 2.6.1 — empirical test and installation report

Date: 2026-10-15. Baseline is the user-supplied `RCAG_2.6.0_complete.zip`.

## Environment
- Python 3.13.5 on Linux; tests do not require a real LLM service or GPU.
- Before changes: `python -m pytest -q` → **82 passed, 2 skipped**.
- After stabilization: `python -m pytest -q` → **111 passed, 2 skipped, 2 warnings, 0 failed**.
- Newly added local regression tests in `tests/test_stabilization_261.py`: **29 passed**.
- The 2 skipped integration tests depend on optional FAISS and Qdrant; these were *not* exercised.
- Warning: multiprocessing `fork()` in multi-threaded test process is deprecated on Python 3.13.
- `python -m coverage run --source=rcag -m pytest -q`, followed by `python -m coverage report -m` → **75% line coverage (overall)**. Coverage undercounts subprocess-invoked CLI. `vector_store.py` 33% because optional backends are not exercised.

## Specific regression evidence
- Duplicate retrieval identifiers no longer produce Recall/nDCG greater than one. Randomized 2,500-example bounded-metric test passed.
- Dense and Hybrid re-index wait for a paused active read before retiring old SQLite/BM25 connections; other searches remain possible during staging.
- `close()` waits until an active read completes and prohibits future reads; close during staged index creation cannot publish a new manifest.
- Parallel Hybrid retrieval across 12 worker threads / 200 tasks uncovered an *additional* SQLite connection sharing error; per-store RLocks were implemented and the same test passed.
- Directory ingestion rejects escaped symlink files and symlinked directories, including direct `openat`/`O_NOFOLLOW` attempt through a symlink ancestor (where supported).
- Correct tokenizer extras declared for both pipeline-level and context-assembler-level settings; no extra emitted if tokenizer is absent.
- Compiled runtime rejects incorrect RCAG version/schema before importing generated code; direct-run generated modules check version and manifest.
- Forged processor Diagnostics cannot overwrite executor `state`, `attempts`, `stage_id`, or duration.
- Default retrieval drops zero-score dense results; explicit `min_score=0.0` preserves opt-in behavior.

## Build/installation verification
- `python setup.py sdist` generated standard `rcag-2.6.1.tar.gz`.
- `python setup.py bdist_wheel` generated standard `rcag-2.6.1-py3-none-any.whl`.
- A fresh Python venv installed the wheel offline (`pip install --no-index --no-deps`). `rcag` and callable `RCAG` imported from site-packages with version 2.6.1, and CLI `--help` succeeded.
- A real text document was indexed with local TF-IDF + SQLite and queried; a newly constructed engine reopened and queried the stored index.
- The source archive was installed independently offline with `pip install --no-build-isolation --no-index --no-deps --target ...` and import/version smoke tests passed.
- Wheel ZIP CRC plus all **46 RECORD entries** (sizes / SHA-256) verified; source distribution included both `rcag/concurrency.py` and the 29-test regression suite.

## Not proven / operational caveats
- Docker CLI was unavailable locally; Docker CI job was added but its success has **not** been observed here.
- GitHub Actions and Windows/macOS runs were not performed locally.
- Optional FAISS/Qdrant, neural embeddings, remote vector store, large-scale load/soak performance, hardware/GPU behavior and API deployment were not validated.
- This is a stabilization release, **not** a certification of production safety for arbitrary untrusted users, arbitrary documents or many distributed processes.
