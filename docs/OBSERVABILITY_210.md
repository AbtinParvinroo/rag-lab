# RCAG Observability — 2.10.0

## OTLP HTTP spans

`rcag.observability_otlp.OTLPHTTPSpanLogger` is an opt-in adapter that turns paired `stage_started` and `stage_finished` events into OTLP/HTTP JSON spans. It can be passed as an observer using `observer=logger.emit` when the runtime accepts an observer callback.

```python
from rcag.observability_otlp import OTLPHTTPSpanLogger

logger = OTLPHTTPSpanLogger(
    "https://otel-collector.example/v1/traces",
    service_name="rcag-prod",
    service_version="2.10.0",
    token_env="RCAG_OTLP_TOKEN",  # optional, if the collector requires bearer auth
)
# Pass logger.emit as the observer callback at the supported runtime boundary.
```

### Export policy

- Export occurs only when the logger is explicitly instantiated and receives events.
- External endpoints require HTTPS. HTTP is accepted only for loopback tests when `allow_insecure_local=True` is explicit.
- Redirects are not followed. Optional bearer credentials are read from an environment variable.
- Exported attributes are allow-listed: execution/pipeline/stage/method identifiers, state, attempts, error type, transport metadata and contract metadata.
- Prompt text, document bodies, retrieved content, model answers, raw exceptions and credentials are not exported as span attributes.
- Trace IDs are normalized to valid 32-hex OTLP IDs; non-hex IDs are deterministically hashed. Span IDs are 16-hex values.
- Export failure raises a typed RCAG error. The integration layer must decide whether observability failure should fail the request or be handled fail-open.

This is a trace/span exporter only. It does not implement OTLP metrics, OTLP logs, a collector, dashboards, alert rules, tail sampling, rotation, or an offline buffer. Those require deployment-level components and tests.

## Source ZIP logs

The existing Source ZIP logging policy remains opt-in. Local JSONL logs are not a substitute for centralized, multi-process aggregation. Production ZIP deployments should explicitly configure their collector and access controls.

## Verification

Unit tests validate emitted OTLP JSON structure, IDs, status mapping, no-prompt export, and a successful local HTTP collector response. A real OpenTelemetry Collector and production TLS/auth setup were not exercised.
