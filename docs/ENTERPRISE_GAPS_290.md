# RCAG Enterprise Gap Register — 2.9.0

This is a prioritized engineering backlog, not a claim that the items below already exist.

## P0 — correctness and safety foundations

1. Add labeled retrieval/answer evaluation datasets with dataset and prompt fingerprints.
2. Define Stage-level timeout, cancellation, retryability and idempotency contracts consistently across local and future remote execution.
3. Add security tests for tenant isolation, document ACL filters, secrets, prompt injection, log redaction and ZIP path/permission handling.
4. Add a clean-environment source ZIP acceptance test that verifies dependencies, per-stage logs, central logs, optional monitoring consent and user modifications.
5. Make release packaging reproducible and validate package-data contents in a fresh virtual environment.

## P1 — quality and observability

1. OCR and layout-aware extraction for PDFs/scans/tables with provenance.
2. Benchmark RAPTOR-style trees against recursive, semantic-boundary and parent/child chunking.
3. Add ColBERT/Late Interaction only with an explicit storage/indexing contract and end-to-end benchmark.
4. Extend graph construction with entity normalization, relation evaluation, community detection and local/global summary retrieval before claiming full GraphRAG.
5. Add OpenTelemetry-compatible traces/metrics export, service-level metrics, alerting and dashboards.
6. Add RAG evaluation beyond lexical proxies: retrieval ground truth, answer correctness, citation quality, claim-level grounding and evaluator calibration.

## P2 — enterprise execution

1. Versioned remote Stage API with authentication, authorization, tenant isolation, idempotency and bounded payloads.
2. Durable job queue, restart recovery, worker health and backpressure.
3. Git provenance for source artifacts, signed manifests, image/SBOM scanning and rollback metadata.
4. Docker, Windows, load, soak and chaos CI on actual supported runners.
5. Cost/latency/quality budgets with explicit SLOs and per-tenant quotas.

## Release gate

Do not describe a deployment as production-certified until its threat model, data access model, live provider integrations, supported platforms, load envelope, recovery behavior and monitoring/alerting are tested and documented.
