# RCAG 2.10.0 — Stage-local Processing Units and Runtime Foundations

## Scope

This release continues the 2.9.0 source tree and retains the 61 registered Stage/Method contracts.

### Stage-local processor refactor

- The implementation bodies formerly collected in `rcag/stages/builtin_processors.py` now live in `rcag/stages/<stage_type>/processors.py` beside the stage-family `schema.json`.
- All 61 Catalog entries resolve to a processor whose `__module__` is the corresponding stage-family `processors` module. This is asserted by `tests/test_remote_observability_210.py`.
- `rcag/stages/builtin_processors.py` is retained as a compatibility dispatch table; it has no processor function bodies.
- `rcag/stages/component_adapters.py` contains the shared, trusted adapter factory. Component-registry methods expose stage-local wrapper functions so the Catalog and Source ZIP retain a per-family Processing Unit boundary.
- `rcag/stage_processors.py` and `rcag/stage_catalog.py` remain compatibility shims.
- Existing stage-local schema files and the generated compatibility snapshot remain the contract source. The catalog loader still fails closed if they drift.

### Safe JSON wire hardening

`SafeJSONCodec.loads()` rejects duplicate object keys. Remote stage payloads use this codec's explicit type allow-list so RCAG dataclasses can cross the HTTP boundary without pickle or arbitrary class imports.

### Remote Stage endpoint protocol

- `RemoteStageClient` and `RemoteStageProcessor` call an explicitly configured HTTP endpoint.
- `make_remote_stage_handler()` creates a standard-library HTTP handler with an explicit Stage/Method allow-list, bearer-token authentication from an environment variable, bounded request/response sizes, input/output contract checks, and bounded process-local idempotency caching.
- Non-loopback HTTP is rejected; production endpoints require HTTPS. Redirects are not followed by the client.
- The handler is intended for local integration tests or behind a production TLS/API gateway. The standard-library server is not itself a production TLS, rate-limiting, or identity-management solution.
- For stages that require runtime dependencies (e.g. a RAG pipeline, index registry or agent), the server must supply a trusted `context_factory`. The default context intentionally injects no such dependencies.

### OTLP tracing

`OTLPHTTPSpanLogger` emits OTLP/HTTP JSON spans for paired `stage_started` and `stage_finished` events. Only allow-listed execution metadata is exported; prompt and document bodies are excluded. It is opt-in and requires an explicitly configured collector endpoint. This implementation exports traces/spans, not a complete Metrics/Logs backend.

### Redis Streams queue primitives

`RedisStreamsQueue` and `RedisStreamsWorker` provide an optional consumer-group queue for whole-job payloads. The worker acknowledges only after the handler succeeds; a handler exception leaves the message pending for explicit stale-claim recovery. Delivery is at-least-once, so handlers with side effects must be idempotent and callers own result persistence, retry limits and dead-letter policy.

This is a distributed work-queue foundation, **not a distributed DAG scheduler**. Redis is optional and the client is injected. Tests use a deterministic fake Redis client; live Redis, multi-host failure recovery, and load/soak behavior were not tested in this environment.

## Compatibility and limitations

- Catalog count remains 61; this release refactors the implementation boundary rather than claiming new RAG algorithm coverage.
- Remote HTTP protocol tests use loopback HTTP only. Public HTTPS, certificates, API gateway policies and remote service quality were not tested.
- OTLP tests use a local HTTP test collector; a real OpenTelemetry Collector was not tested.
- Redis queue behavior was tested with a fake Redis Streams API, not a running Redis server.
- The release is not certified for public Production deployment, Windows or Docker deployment.
