# RCAG 2.13.0 Operations Guide

## Delivery profiles

### `managed-runtime`
Use the repository Dockerfile and `compose.yaml`. Copy `.env.example` to `.env`; replace the bearer token with a randomly generated secret (24+ characters) and set an opaque 32-character lowercase hexadecimal tenant ID. Never commit `.env`. The Compose host port is bound to `127.0.0.1:8088`, the container runs as UID 10001, its root filesystem is read-only, and `/data` is a named persistent volume. Put a hardened TLS reverse proxy in front of the service for remote access. Do not publish port 8088 directly to a public interface.

Commands:

```sh
cp .env.example .env
# edit .env and replace all example credentials
# Build and start
 docker compose up --build -d
# Health and readiness
 curl -fsS http://127.0.0.1:8088/healthz
 curl -fsS http://127.0.0.1:8088/readyz
# Bounded-cardinality metrics
 curl -fsS http://127.0.0.1:8088/metrics
# Stop without deleting persistent data
 docker compose down
```

`docker compose down -v` deletes the named data volume and should be treated as destructive. Store API and model credentials in a production secret manager; the `.env` file is a local development convenience only.

## Durable job state

`SQLiteJobStore` persists job payload, state, attempt count, cancellation flag, idempotency key, result, error class, and state-event history. It accepts finite JSON payloads only. Reusing an idempotency key with the same payload returns the original job; reusing it with a different payload is rejected. `max_attempts` bounds retries and exhausted jobs enter `dead_letter`.

`DurableJobWorker` runs one due job at a time and applies capped exponential retry delays. A running handler must periodically call `context.raise_if_cancelled()` for cooperative cancellation. Keep payloads free of secrets and personal data; only the exception class is persisted, not its message or stack trace. SQLite is intended for local/single-host deployments on a reliable local filesystem. For multi-host workers, use a shared transactional database or Redis-backed coordination with a durable result store and explicitly tested recovery semantics.

## Metrics and traces

`MetricsRegistry` is process-local and has allow-listed label keys. It does not store request bodies, prompt text, user IDs, or arbitrary labels. Use `trace_context()` to carry a trace ID across nested synchronous operations. `RotatingExecutionLogger` bounds local JSONL file size and backup count. Its rotation lock is process-local; do not use a shared log file as a multi-process aggregator.

For centralized operations, connect the service to a collector, define dashboards and alerts for request failures, job retries/dead letters, latency and storage availability, and test exporter outage behavior. Exporters and endpoints must use TLS/authentication where they cross trust boundaries. Establish retention and redaction rules before sending production telemetry.

## Minimum release gate

1. Clean build wheel and sdist; verify versions, manifest and hashes.
2. Install both artifacts in isolated environments outside the checkout.
3. Generate and install a selected-method Source ZIP independently; run included tests.
4. Run full CI matrix on Linux Python 3.10–3.13 and Windows Python 3.12–3.13.
5. Build the container and exercise `/healthz`, `/readyz`, `/metrics`; verify persistence after restart and that the published host port is loopback-only.
6. Run target-environment integration tests for Redis if used, retries, DLQ, idempotency, cancellation, restart recovery, and load/soak/chaos.
7. Record measured SLOs and capacity thresholds. Do not infer Production Ready from unit tests alone.

### Optional observability stack

The optional `observability` Compose profile provides Prometheus scraping and alert rules, a provisioned Grafana dashboard, and an OpenTelemetry Collector OTLP receiver. Its Prometheus/Grafana host ports are loopback-only. Before starting it, set `GF_SECURITY_ADMIN_PASSWORD` in `.env` to a strong secret:

```sh
docker compose --profile observability up --build -d
# Prometheus targets/rules
curl -fsS http://127.0.0.1:9090/-/healthy
# Grafana is local only: http://127.0.0.1:3000
```

The collector's included `debug` exporter is a development validation sink, not a durable trace backend. The application metrics endpoint is scraped by Prometheus; the collector is not automatically wired into request tracing. Configure the application's opt-in OTLP span logger to a TLS-protected collector endpoint or place a hardened TLS gateway in front of the collector. Do not send production telemetry over plaintext across a trust boundary. Alert rules are starter rules and must be tuned to measured baseline traffic before paging.
