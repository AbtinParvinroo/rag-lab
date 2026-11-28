# RCAG Enterprise Gap Register — 2.10.0

The items below are explicit non-claims: they were not verified as complete in this release.

| Area | Current verified state | Remaining work before Production claims |
|---|---|---|
| Stage architecture | 61 Catalog processors resolve to stage-local `processors.py` modules; local schemas remain authoritative | Decompose large family modules further where justified; add static lint/type checks and per-stage contract docs |
| Remote Stage calls | Local HTTP protocol tests cover auth, bounds, contracts, redirect rejection and idempotency cache | TLS/API gateway deployment, external identity integration, rate limiting, secret rotation runbook, network fault and load tests |
| Idempotency | Bounded in-process cache with request-hash conflict detection | Shared durable idempotency store for multiple server processes and restarts |
| Distributed jobs | Redis Streams adapter and worker tested against a fake Redis client | Live Redis integration, deployment config, DLQ/retry budgets, persisted job state/results, cancellation, graceful shutdown and chaos tests |
| Distributed DAG | Not implemented by Redis worker; local graph scheduler remains local | Distributed DAG scheduler, remote dependency resolution, durable checkpoints and recovery semantics |
| Observability | OTLP/HTTP JSON spans tested with a local collector stub; sanitized local JSONL logs remain available | Real Collector test, metrics/logs export, dashboard, alerts, buffering, sampling, retention and privacy review |
| Retrieval quality | Existing 61 methods and deterministic tests | Representative labeled corpora, ablations, confidence intervals, latency/cost trade-offs and continuous regression gates |
| Tree / Graph | RAPTOR-style tree and bounded graph extraction/path primitives exist | Research-faithful RAPTOR reproduction, full local/global GraphRAG pipeline, graph quality labels and comparative benchmarks |
| Security | Allow-list, contract validation, token env vars, bounded payloads, redirect rejection and safe JSON wire codec | Threat model, penetration test, tenant isolation, managed secrets, TLS policy, audit retention and dependency scanning |
| Packaging | Source/wheel/sdist smoke tests are planned for this release | Windows/Docker builds, SBOM/provenance signing, reproducible build verification and upgrade/rollback drills |

No table entry should be interpreted as certification for public Production deployment.
