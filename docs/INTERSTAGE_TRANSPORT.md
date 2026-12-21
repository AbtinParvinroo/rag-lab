# RCAG Inter-Stage Transport — 2.8.3

## Scope

Schema-v2 execution now has an explicit transfer boundary between producer output ports, consumer input ports, and public pipeline outputs. It is a **local execution transport**, not a distributed message broker. By default `IndexHandle` resolves through an in-process `IndexRegistry`; constructing `IndexRegistry(path=..., accessor_factory=...)` additionally provides a durable SQLite-backed handle registry shared by cooperating processes on the same host.

## Modes

```yaml
schema_version: "2"
pipeline:
  id: support_rag
  config:
    max_workers: 1
    fail_fast: true
    transport:
      mode: auto
      inline_threshold_bytes: 262144
      max_payload_bytes: 67108864
```

- `in_process`: direct Python object references. Fastest; processors must treat upstream values as read-only. Nested mutable values are not copied.
- `json`: round-trip every output through the versioned `SafeJSONCodec`. Unsupported custom classes fail the stage rather than silently bypassing the boundary.
- `artifact`: serialize each output and place it in an execution-scoped temporary file with a SHA-256 checksum.
- `auto`: use inline JSON for serialized payloads at or below the configured threshold and a temporary artifact above it.

`in_process` remains the default when no `transport` setting exists, preserving old schema-v2 fingerprints and behavior.

## Wire contract

Every published output is represented internally by a `TransferEnvelope` containing:

- wire schema version and execution ID;
- source stage and source port;
- semantic contract kind/version and a fingerprint of the contract extension;
- transport mode, serialized byte count, and SHA-256 when serialized;
- inline payload bytes or an opaque artifact ID.

The receiver verifies the execution ID, expected source port, contract fingerprint, payload length and checksum, then validates the decoded value against the target `PortContract`. Raw payloads, prompts, and document text are not written to the execution logger; only transfer metadata is recorded.

## Serialization safety

`SafeJSONCodec` supports primitives, string-keyed dictionaries, lists/tuples, and an explicit allow-list of RCAG dataclasses. It rejects arbitrary objects, non-finite floats, cyclic references, non-string mapping keys, unknown type tags, excessive nesting, and excessive item counts. It never calls `pickle`, `eval`, or dynamic imports from the wire payload. Since 2.15.0, `bytes` values (used by `ImageBatch` and `BlobBatch` records) are encoded as a strictly validated `{"__rcag_wire_type__": "bytes", "b64": ...}` tag and decoded only after allow-list and payload-size checks; binary data is never interpreted as Python objects.

Custom Python processors may continue to use `in_process`. To cross a JSON/artifact boundary, their values must be mapped to a supported RCAG contract or a JSON-shaped `JsonObject`/`Text` contract. The runtime intentionally does not infer a serialization format for unknown custom classes.

## Artifacts and lifecycle

Artifact files are created in a private, unique execution directory, written through a temporary file and atomic rename, verified on read, and deleted when the graph finishes or fails. A configured `transfer_root` is for local temporary storage; the root itself may not be a symlink. If cleanup fails, the cleanup error is visible instead of being silently ignored. Process termination can leave an execution directory behind; operators should clean old `rcag-transfer-*` or execution-prefixed directories under their configured temporary root according to their retention policy.

## Index handles

An `IndexHandle` contains an opaque identifier, backend ID, and generation ID. Ownership and revocation are checked by `IndexRegistry`. Serialization preserves only the handle token, not the accessor or database connection.

The default `IndexRegistry()` keeps active handles in process memory. For cooperating processes on the same host, pass a SQLite path and a trusted `accessor_factory(owner=..., backend=..., generation=...)`:

```python
from rcag.index_handles import IndexRegistry

registry = IndexRegistry(
    "/var/lib/rcag/index-handles.sqlite3",
    accessor_factory=my_trusted_accessor_factory,
)
handle = registry.register(owner="tenant-a", backend="sqlite", generation="g1",
                           ttl_seconds=3600)
accessor = registry.resolve(handle, owner="tenant-a")
```

Persistent rows store only a SHA-256 digest of the handle token plus owner, backend, generation, and optional expiry; raw tokens never reach the database. `revoke` removes the row so other processes reject the handle, and `ttl_seconds` expires capabilities without explicit revocation. `accessor_factory` is trusted application code and must not be populated from pipeline YAML or untrusted input. `close()` releases only local cached accessors; call `revoke` to invalidate a persisted handle. This is a host-local shared capability store, not a remote index service or a multi-host security boundary; use platform file permissions and OS access control for the database file.

## Complexity

- `in_process`: O(1) envelope creation, excluding processor work; values are shared by reference.
- `json`: O(n) serialization and O(n) deserialization in payload size; creates a copy at each edge.
- `artifact`: O(n) serialization, write, read and deserialization, plus disk I/O; peak serialized buffer is currently in memory, so this is not streaming serialization.
- `auto`: same as JSON for small payloads and artifact mode for larger payloads. It reduces inline transport size but does not eliminate the current in-memory serialization buffer.

## Failure semantics

A serialization, checksum, contract, or artifact-read failure is a stage failure. Downstream stages whose required input is missing are blocked. `fail_fast` remains governed by the graph scheduler. No failed transfer is replaced with the original Python object as a fallback.

## Not implemented

- HTTP/gRPC transport between independently running stage services;
- distributed broker/queue, retries across network boundaries, or exactly-once delivery;
- streaming JSON encoding or chunked artifact transfer;
- cross-host `IndexHandle` resolution (the persistent SQLite registry is host-local);
- encryption at rest for temporary artifacts or the persistent handle/idempotency databases beyond operating-system permissions.
