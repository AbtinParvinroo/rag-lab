# RCAG 2.8.1 — local verification report

Environment: Python 3.13.5 / Linux x86_64. Baseline from original 2.8.0 source: **145 passed, 2 skipped, 2 warnings**. Updated source: **179 passed, 2 skipped, zero failed**. No tests were deleted. New tests are in `tests/test_architecture_281.py`.

- 2 skipped: `faiss-cpu` and `qdrant-client` extras not installed.
- 2 runtime warnings: `multiprocessing.fork` with a multi-threaded parent in Python 3.13.
- Coverage: **77% of 5067 measured Python statements**, 1154 uncovered (one extra coverage warning).
- Verified: actual local file-to-chunk-to-vector DAG; custom trusted processor; project-specific object schema; source ZIP Python execution; central logging; model HTTP mocked transport; CLI source export; compileall; built artifacts and installation reported separately.
- Optional neural models, hosted API, Windows, Docker, load/security tests and semantic answer correctness are NOT verified.

Commands from repository root:

```bash
python -m pytest -q -rs
python -m pytest -q --cov=rcag --cov-report=term
python -m compileall -q rcag RCAG
python setup.py sdist bdist_wheel
python -m rcag.cli validate-pipeline examples/pipeline_contract_281.yaml
python -m rcag.cli export-source --methods recursive tfidf lexical --output selected.zip
```
