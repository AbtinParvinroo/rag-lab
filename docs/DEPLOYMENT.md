# Deployment guidance — RCAG 2.8.3

The built-in managed API is a loopback-only local service, not a public-facing production gateway. For deployment requirements, known limits, and release decision, see [PRODUCTION_READINESS_283.md](PRODUCTION_READINESS_283.md). The service requires an external TLS/authentication gateway before public exposure; request quotas are process-local and there is no distributed queue or worker service.

For exact local startup and API examples, see [RUN_PROJECT_FA.md](../RUN_PROJECT_FA.md). For inter-stage transfer modes and temporary artifact handling, see [INTERSTAGE_TRANSPORT.md](INTERSTAGE_TRANSPORT.md).
