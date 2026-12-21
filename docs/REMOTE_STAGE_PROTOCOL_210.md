# Remote Stage Protocol — RCAG 2.10.0

## Purpose

The protocol allows a locally orchestrated RCAG workflow to call a Stage/Method running in another service. The local graph scheduler remains the orchestrator; this feature does not turn the scheduler into a distributed DAG scheduler.

## Client usage

```python
from rcag.transport.remote_stage import create_remote_stage_processor

processor = create_remote_stage_processor(
    "chunking/recursive",
    "https://stage-service.example/v1/stages/invoke",
    token_env="RCAG_STAGE_TOKEN",
)
```

The returned callable follows the `(ports, config, trusted_context) -> output_ports` signature. To use it in a custom Catalog, register the returned processor in a trusted `StageMethod`. Pipeline YAML cannot choose arbitrary URLs, set credentials, or import Python code.

## Server usage

```python
from http.server import ThreadingHTTPServer
from rcag.stage_catalog import standard_catalog
from rcag.transport.remote_stage_server import make_remote_stage_handler

handler = make_remote_stage_handler(
    standard_catalog(),
    stage_method_ids=["chunking/recursive"],  # explicit allow-list
    token_env="RCAG_STAGE_TOKEN",
)
server = ThreadingHTTPServer(("127.0.0.1", 8080), handler)
server.serve_forever()
```

This example is for local integration only. For production, place the handler behind a TLS-terminating gateway or use a server framework that provides TLS, identity integration, rate limits, request quotas, and operational health checks. Do not bind an unauthenticated development server to a public interface.

For shared durable idempotency across workers and restarts, pass `idempotency_db_path` to `make_remote_stage_handler` (and optionally `idempotency_wait_seconds`, default 5):

```python
handler = make_remote_stage_handler(
    standard_catalog(),
    stage_method_ids=["chunking/recursive"],
    token_env="RCAG_STAGE_TOKEN",
    idempotency_db_path="/var/lib/rcag/stage-idempotency.sqlite3",
)
```

For methods that require a `RAGPipeline`, `IndexRegistry`, or `BoundedAgent`, provide a trusted `context_factory(stage_method_id, trace_id, request_payload)` that injects the dependency. The default server context does not inject runtime dependencies.

## Protocol v1

- Route: `POST /v1/stages/invoke`
- Content type: `application/json`
- Required headers: `Authorization: Bearer <token>`, `X-RCAG-Protocol-Version: 1`, `X-RCAG-Trace-ID: <trace>`, `Idempotency-Key: <key>`
- Request fields: `protocol_version`, `stage_method_id`, `trace_id`, `idempotency_key`, `inputs`, `config`
- Response fields: `protocol_version`, `trace_id`, `outputs`
- `inputs` and `outputs` use `SafeJSONCodec` wire envelopes. Only explicitly allow-listed RCAG dataclasses can cross the wire; pickle and dynamic imports are not used. Binary fields in `ImageBatch`/`BlobBatch` are carried as tagged base64 inside those envelopes and count toward the same body-size limits.
- Both sides check output/input port names; the server validates local input and output PortContracts. A Catalog-bound client additionally validates its output PortContracts.
- Duplicate JSON object keys, non-finite JSON numbers, invalid trace IDs, mismatched trace headers, unapproved Stage/Method IDs, and oversized bodies are rejected.

## Security and delivery semantics

- HTTPS is required except when HTTP is explicitly enabled for loopback testing. URL userinfo and fragments are rejected, and redirects are not followed.
- Bearer tokens are read from environment variables; never place secrets in YAML, source code, or logs.
- The server has an explicit Stage/Method allow-list and returns generic error bodies rather than exception text.
- By default successful responses are cached in process memory by a token-scoped idempotency key and request hash for a bounded TTL. Concurrent requests with the same key are serialized per key, so only one same-process execution runs for identical concurrent requests. A key reused with different request bytes returns HTTP 409.
- With `idempotency_db_path`, the handler uses a SQLite-backed store with WAL and `BEGIN IMMEDIATE` transactions. Entries survive restarts and are shared by workers opening the same host-local database file. The table stores only token-scoped key digests, request hashes, state, and serialized responses. An in-flight key is reserved with a pending lease; a concurrent caller polls up to `idempotency_wait_seconds` and then receives HTTP 503 `idempotency_in_progress`. Failed stage validation/execution releases the pending row so it can be retried; successful execution marks it completed until TTL expiry. The entry cap evicts the least-recently-used completed rows and returns HTTP 503 `idempotency_capacity_exceeded` if all slots are pending. Store errors return HTTP 503 `idempotency_store_unavailable` without leaking details. Use a shared SQLite service or a dedicated distributed store for multi-host deployments; protect the database file with operating-system permissions.
- Client transport failures and HTTP 429/5xx are marked retryable, but the client does not retry internally. Any configured retry policy must consider idempotency and side effects.
- Request/response bounds are enforced before unbounded reads. No raw request payload is written to server logs by this handler.

## Verified and unverified

Covered by local tests: loopback client/server round-trip, RCAG dataclass serialization, bearer auth, allow-list rejection, contract validation, response bounds, redirect rejection, retryable HTTP 503 classification, same-process idempotency replay/conflict, and SQLite idempotency replay across handler/server restarts, conflict, failed-execution release, pending-lease busy/capacity bounds, and cross-instance sharing.

Not verified: public HTTPS/TLS termination, API gateway behavior, external identity providers, multi-host shared idempotency stores, live service-to-service latency, network partitions, and production load.
