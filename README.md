# RCAG

**A build and monitoring toolchain for RAG pipelines.**

RCAG turns a retrieval-augmented-generation system from scattered glue code into
a set of typed, independently deployable stages that can be composed at runtime.
You get a reproducible source project, a versioned runtime contract, and
observability over both execution and the models behind it.

RCAG is **self-hosted and source-only**: it runs on a cloud VM or a desktop,
and it delivers source code to the user. It does not provide a hosted cloud
environment.

---

## What it actually guarantees

1. **Correct hand-off at every stage boundary.** Each stage declares an input
   and output contract. Data crossing a boundary is validated; mismatches fail
   loudly instead of silently corrupting a pipeline.
2. **A deployable source project.** The selected pipeline is exported as a
   folder/file-structured source tree, together with `pyproject.toml`,
   `README.md`, tests, a per-file SHA-256 manifest, and Docker/Compose/Kubernetes
   deployment scaffolding.
3. **Method selection for the given data.** The Oracle prunes candidates by
   hard constraints (contract compatibility, installed dependencies, local-only
   or sensitive-data policy) and ranks the rest only on measured observations.

> The Oracle and its scoring data are proprietary and are not part of exported
> customer source.

## What RCAG is not

- It is not a hosted RAG service and does not run in a cloud you operate.
- It is not a fixed pipeline: there is no mandatory static chain. Stages can be
  called as endpoints, inserted between existing stages, or replaced by
  third-party implementations that satisfy the same contracts.
- It does not claim a quality guarantee without a measurable acceptance check.

---

## Requirements

- Python 3.10+
- No mandatory third-party runtime dependency for the base package.

Optional groups:

```bash
pip install -e ".[yaml]"        # YAML pipeline authoring (compile / validate)
pip install -e ".[documents]"   # PDF, DOCX, HTML parsing
pip install -e ".[neural]"      # sentence-transformers embeddings / rerankers
pip install -e ".[faiss]"       # FAISS vector store
pip install -e ".[qdrant]"      # Qdrant vector store
pip install -e ".[redis]"       # Redis Streams queue
pip install -e ".[nli]"         # local NLI grounding checks
pip install -e ".[ocr]"         # Tesseract OCR over ImageBatch
pip install -e ".[image]"       # CLIP image embeddings
pip install -e ".[test]"        # pytest
```

## Quickstart

```bash
# 1. Inspect the trusted stage catalog
rcag components

# 2. Validate and compile a declarative pipeline
rcag validate-pipeline examples/pipeline.yaml
rcag compile examples/pipeline.yaml --output ./build/pipeline.compiled
rcag inspect-artifact ./build/pipeline.compiled
rcag run-artifact ./build/pipeline.compiled graph --inputs-json '{"question": "hello"}'

# 3. Export the selected methods as a standalone source project
rcag export-source --methods recursive tfidf lexical --output ./build/project.zip
# Opt-in trusted stage families are declared explicitly on export:
rcag export-source --methods ingestion/table-files modeling/linear-regression-fit \
  --output ./build/modeling.zip --stage-registrar modeling=rcag.stages.modeling:register_modeling_methods

# 4. Serve the managed runner locally (loopback only, bearer auth)
rcag serve --root ./data
```

Compiled artifacts are **runtime-dependent**: they record the RCAG version,
component versions, and an execution-plan fingerprint, and require the declared
package to be installed. A compiled artifact is one execution mode, not the
product.

---

## Architecture at a glance

| Layer | Responsibility |
|---|---|
| `rcag/contracts/` | Typed stage I/O and versioned port contracts |
| `rcag/stages/` | Trusted method implementations and the stage catalog |
| `rcag/compiler/` | Parse, validate, normalize, fingerprint, and build artifacts |
| `rcag/runtime/` | Stage execution, DAG orchestration, checkpoints |
| `rcag/execution/` | DAG scheduler, durable jobs, Redis Streams workers |
| `rcag/transport/` | Safe payload encoding, envelopes, checksums, remote stages |
| `rcag/observability*.py` | Structured logs, metrics, OTLP export |
| `rcag/managed_api.py` | Loopback-only bounded HTTP runner with bearer auth |
| `rcag/oracle*.py` | Proprietary method selection and benchmarking |

### Stage protocol (summary)

- A stage is addressed by `stage_type/method` (for example `embedding/tfidf`).
- Each stage declares named input and output ports with a contract `kind` and
  `version`. `JsonObject` and `Context` ports may carry a validated JSON Schema
  extension.
- Remote stages speak JSON over HTTP with a versioned envelope
  (`protocol_version`, `stage_method_id`, `trace_id`, `idempotency_key`,
  `inputs`, `config`) and an `Authorization: Bearer` header.
- No arbitrary Python callable, import path, or provider URL is ever loaded from
  pipeline YAML. Only registered, trusted processors execute.
- The transport codec allow-lists dataclass types and never uses pickle.
- Typed media contracts cover text, numeric (`TableBatch`/`VectorBatch`),
  image (`ImageBatch`), and binary blobs (`BlobBatch`); image and blob payloads
  cross JSON/artifact/endpoint transports as length-bounded tagged base64.
- Optional trusted stage families can be registered on a custom catalog without
  changing the built-in method count; see `rcag.stages.modeling` for the opt-in
  linear-regression and mean-baseline methods documented in
  [docs/V2_PIPELINES.md](docs/V2_PIPELINES.md#opt-in-supervised-modeling-2150).

## Reproducibility

- Every exported project contains `export_manifest.json` with the package
  version and a SHA-256 per file.
- Compiled artifacts contain a manifest with `rcag_version`,
  `execution_plan_fingerprint`, per-stage `component_version`, and file hashes.
- Dependency sets are pinned through the project's `pyproject.toml` and the
  generated `requirements*.txt`.

## Monitoring

RCAG emits structured execution events, counters/gauges, and OTLP spans. The
observability profile ships a Prometheus + Grafana + OpenTelemetry collector
stack under `deploy/`.

Model-aware monitoring records, per run and per export:

- provider and model identifier,
- model artifact digest and parameters,
- quality and evolution scores over time, so model changes are visible as a
  trend rather than discovered after a regression.

## Deployment

The repository includes deployment scaffolding:

- `Dockerfile` and `.dockerignore`: non-root runtime image (`USER 10001:10001`)
  serving the managed API on port 8088 with a `/data` volume and `/healthz`
  healthcheck.
- `compose.yaml`: local API on `127.0.0.1:8088` with an optional `observability`
  profile; it reads `.env` and requires `RCAG_SERVE_TOKEN` and
  `RCAG_SERVE_TENANT`.
- `deploy/k8s/`: Deployment, Service, ConfigMap, Secret example, PVC, and
  kustomization for the managed API.
- `.env.example` (development) and `.env.production.example` (production). Copy
  the appropriate template to `.env`, set unique credentials, and never commit
  it.

Environment modes are controlled by `RCAG_ENV`:

- `development` (default): accepts 24+ character bearer tokens and loopback LLM
  defaults.
- `production`: requires 32+ character bearer tokens and explicit
  `RCAG_LLM_BASE_URL` and `RCAG_LLM_MODEL` values; startup fails instead of
  falling back to localhost defaults.

Validate the Compose file with `docker compose --env-file .env config`, or build
with `docker compose up --build`. For Kubernetes, edit `deploy/k8s/configmap.yaml`,
create the Secret from `deploy/k8s/secret.example.yaml` with real values, then
apply `kubectl apply -k deploy/k8s`. The Deployment runs as non-root with a
read-only root filesystem, dropped capabilities, resource limits, `/healthz` and
`/readyz` probes, and a persistent `/data` volume; it binds inside the pod only
behind a ClusterIP Service, so expose it through a reviewed TLS/authentication
gateway.

Source exports and compiled artifacts ship the same deployment templates
(`Dockerfile`, `.dockerignore`, `.gitignore`, `.env.example`,
`.env.production.example`, `compose.yaml`, and `deploy/k8s/`). Compiled artifact
images require the declared `rcag` distribution from a configured package index
or local wheelhouse. These files are scaffolding: container builds, cluster
scheduling, TLS termination, and secret-manager integration must be validated in
the target environment.

## Security

- The built-in server binds to loopback only; exposing it requires an explicit
  opt-in and a reviewed TLS/authentication gateway.
- Bearer tokens are compared in constant time and must be at least 24 characters
  in development and 32 characters in production.
- `/healthz`, `/readyz`, and `/metrics` are unauthenticated operational probes;
  every `/v1/` data operation requires bearer authentication.
- `.env` is git-ignored; `.env.example` and `.env.production.example` document
  required variables without secrets.
- Do not commit credentials. Generate them per deployment:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

## License

Proprietary. Copyright (c) 2025 Abtin Parvinroo. All rights reserved.
See [License.md](License.md).
