# Distributed Work Queue Foundation — RCAG 2.10.0

`rcag.execution.redis_streams.RedisStreamsQueue` and `RedisStreamsWorker` provide optional Redis Streams consumer-group primitives for distributing whole-job payloads among workers. Install `rcag[redis]` to use redis-py, then inject a configured client.

```python
import redis
from rcag.execution.redis_streams import RedisStreamsQueue, RedisStreamsWorker

client = redis.Redis.from_url("redis://...", decode_responses=False)
queue = RedisStreamsQueue(client, stream="rcag:jobs", group="rcag-workers")
queue.enqueue({"pipeline_id": "pipeline-01", "inputs": {"query": "..."}}, job_id="job-01")
worker = RedisStreamsWorker(queue, handler=run_and_persist_job)
result = worker.run_once("worker-01", block_ms=1000)
```

Use a secret manager for the Redis URL and TLS/authentication settings in real deployments; the illustrative URL above is intentionally incomplete.

## Semantics

- Payloads must be finite JSON objects with string keys and are bounded by `max_payload_bytes`.
- Consumer groups support multiple workers; `claim_stale()` uses `XAUTOCLAIM` and requires Redis 6.2+.
- The worker ACKs only after the handler returns successfully. On handler failure, the message remains pending for recovery.
- Delivery is at-least-once. A process can perform a side effect and crash before ACK, so handlers must be idempotent.
- Results are not automatically persisted. Retry budgets, dead-letter routing, cancellation, job-state storage, metrics, and exactly-once side effects are not provided by this primitive.

This queue is not wired as a replacement for `StageGraph` or `GraphRuntime`; it distributes whole jobs whose handler owns orchestration. Full distributed DAG scheduling and end-to-end worker recovery remain future work.

## Verification

A fake Redis Streams client tests group creation, enqueue/claim, ACK-on-success, pending-on-failure, stale reclaim, and payload bounds. No live Redis server or multi-host deployment was used in the test environment.
