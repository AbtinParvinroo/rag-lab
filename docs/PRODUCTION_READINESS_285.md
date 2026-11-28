# RCAG 2.8.5 — Production Readiness Assessment

## Decision

**Status: not certified for public production deployment.** The release is locally verified on Python 3.13.5/Linux, with 269 passing tests, 2 optional-dependency skips and 0 failures. This does not establish availability, security or performance under production traffic.

## Verified in this environment

- Full non-instrumented test suite: 269 passed, 2 skipped, 0 failed.
- Bytecode compilation of `rcag` and `RCAG` packages.
- Wheel built and installed into a fresh virtual environment; package imports, CLI, catalog loading and `pip check` succeeded.
- sdist built; installation succeeded when the host setuptools build backend was supplied to a test venv. The shared-site test venv's `pip check` reports an unrelated `moviepy`/`pillow` conflict, so that is not a clean dependency-environment verification.
- A compiled schema-v2 artifact was loaded outside the source checkout and executed through ingestion, parsing, cleaning, metadata enrichment, chunking and TF-IDF embedding. `VectorBatch` was emitted as structured JSON.
- Oracle catalog and JSON fixture benchmark CLI commands executed from the installed wheel.
- Source archive and compiled artifact ZIP integrity checked; release checksums generated.

## Not verified / remaining blockers for public service

- Windows and Docker execution.
- FAISS and Qdrant runtime integration; optional tests were skipped because packages were absent.
- Load, soak, chaos and multi-worker concurrency tests.
- TLS termination, production identity provider integration, secret rotation, audit retention and deployment-specific threat review.
- Distributed queues, cross-process index handles and distributed quota enforcement.
- Remote HTTP/gRPC stage transport and broker recovery.
- Live model-provider tests, actual provider billing verification, GPU/memory profiling and representative production datasets.
- Full semantic verification quality and autonomous Evolution. Quality/cost/complexity/evolution ranking requires explicit project evaluators; no automatic factuality guarantee exists.

## Required before public deployment

1. Define the deployment threat model, tenant isolation boundaries and retention policies.
2. Put the loopback service behind a reviewed TLS/authentication gateway; test authorization failures and tenant isolation under concurrency.
3. Add durable job queueing and restart recovery if long-running indexing is exposed to clients.
4. Run load/soak/chaos tests on representative corpora and record p50/p95/p99 latency, memory, storage and failure recovery.
5. Run Windows/Docker CI on actual supported runners and install optional integrations in dedicated CI jobs.
6. Define quality/cost/complexity/evolution metric protocols and benchmark datasets before using Oracle scores for automated production decisions.

## Oracle-specific guardrails

- Hard constraints are deterministic and explain exclusions.
- Capabilities are declared metadata; unknown custom metadata is not treated as support.
- Benchmark latency is measured locally. Quality, cost, complexity and evolution are never inferred from latency alone.
- Partial benchmark runs are not ranked.
- Complexity classes are engineering classifications, not formal complexity proofs.
