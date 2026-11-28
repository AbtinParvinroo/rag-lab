# RCAG 2.8.0 — local verification and test report

## Environment

- Source baseline: `RCAG_2.7.0_SOURCE_COMPLETE.zip` (extracted unchanged before edits)
- Python: 3.13.5, Linux x86_64, pytest 9.0.2
- Baseline command: `python -m pytest -q -rs` → **129 passed, 2 skipped, 0 failed, 2 warnings**.
- 2.8 command: `python -m pytest -q -rs` → **145 passed, 2 skipped, 0 failed, 2 warnings**.
- Coverage command: `python -m pytest --cov=rcag --cov-report=term -q -rs` → **145 passed, 2 skipped, 0 failed; 76% line coverage** (4518 statements, 1064 not executed). A third intermittent ResourceWarning occurred in that run, see below.
- Syntax: `python -m compileall -q rcag RCAG` → passed.

## Regression evidence

New test file `tests/test_hardening_280.py`: 16 passing tests. The tests verify true/false fail-fast paths, blocked descendants, in-flight worker drain and finally cleanup, optional-stage blocking, cancellation interrupting retry backoff, real YAML propagation through compiler/runtime, forged plan version rejection, Agent failure propagating to DAG, post-planner timeout/cancellation, original error causes, graph bounds, Hybrid+Graph+Hierarchy+generation through the actual RAGPipeline and reload, and evaluation/citation membership.

Independent artifact run through *installed wheel*: `rcag run-artifact ... graph --inputs-json '{"question":"  alpha    beta  "}'` succeeded with an output containing `alpha beta | Question: ...`. A separately compiled YAML `fail_fast: false` artifact ran with a missing external input: independent output `continued` was preserved, overall status **failed** and CLI exit code **2**, as intended.

An older hierarchical retrieval test failed once on the first full-suite attempt in this development run, then passed when executed alone and when the full suite was rerun. The retrieved top-k could previously be consumed by parents; hierarchy mode now oversamples and prioritizes child hits. The affected old test passed in five additional independent repetitions after the change. This is **not** evidence that every environment is free of ranking instability.

## Install and artifact verification

1. `python setup.py sdist bdist_wheel`: both archives built successfully; final rebuilt archives derive from the cleaned release source.
2. Fresh isolated wheel venv, `pip install --no-deps --no-index ...whl` → successful; imports `rcag` and callable `RCAG`, version=2.8.0, real hybrid SQLite/TF-IDF indexing and retrieval passed. `pip check` should be performed on final wheel environment.
3. Source distribution installed outside the source checkout with no build isolation, using installed system setuptools as build tooling after an initial environment error. The first attempt could not import the build backend; the subsequent build/install succeeded. The sdist venv lacked the optional PyYAML module, so **compile from YAML** correctly raised a missing-extra error there. Loading and running the *precompiled* schema-2 artifact via sdist-installed RCAG succeeded without PyYAML.
4. Manifest integrity inspection, CLI graph execution and direct generated `pipeline.py` execution passed in the wheel venv, outside the development working directory. The artifact depends on installed rcag==2.8.0; it is NOT self-contained, nor a sandbox.

## Skips and warnings

- **Skip 1:** FAISS integration; `faiss-cpu` optional dependency unavailable.
- **Skip 2:** Qdrant integration; `qdrant-client` optional dependency unavailable.
- **Two pytest warnings:** Python 3.13 `multiprocessing` warns that `fork()` in a multithreaded process can deadlock (test for hard process-isolated tool timeout). Do not assume Windows/spawn behavior from this Linux test.
- During one `--cov` run, an additional `ResourceWarning` about an unclosed SQLite connection surfaced while a python-docx test was running. The affected normal test suite subsequently completed cleanly; an exhaustive leak/provenance analysis has not been performed. It remains a diagnostic to investigate under production-scale workloads.

## Unsupported/untested

Windows, Docker/CI execution, FAISS, Qdrant service/client, model SDKs, hosted multi-tenant service, force-stop of arbitrary synchronous planner, recursive summaries/RAPTOR, automatic semantic graph extraction, and true factual entailment verification remain **unverified or not implemented**. No production performance improvements are claimed.

Additional regression: the compiled DAG ZIP preserves the complete output directory name, including dots in the version string. `tests/test_hardening_280.py` includes this check.
