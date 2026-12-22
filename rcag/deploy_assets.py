"""Deterministic deployment scaffolding for source exports and compiled artifacts.

The generated files are build/deployment templates, not a certification that a
particular container runtime, Kubernetes cluster, TLS gateway, or secret manager
has been provisioned. Secret files contain placeholders only.
"""
from __future__ import annotations

from . import __version__

_DEPLOYMENT_TARGETS = frozenset({"source", "compiled-v1", "compiled-v2"})
_K8S_APP_NAME = "rcag-export"


def _env_example(*, production: bool = False) -> str:
    if production:
        header = (
            "# RCAG production environment template. Copy to .env.production and fill real values.\n"
            "# Never commit .env or .env.production. RCAG_ENV=production requires explicit\n"
            "# RCAG_LLM_BASE_URL and RCAG_LLM_MODEL values and 32+ character bearer tokens.\n"
        )
        mode = "production"
        base_url = "https://llm.example.invalid/v1"
        model = "replace-with-production-model"
    else:
        header = (
            "# RCAG development environment template. Copy to .env and fill placeholders.\n"
            "# Never commit .env. Use RCAG_ENV=production with .env.production.example for production.\n"
        )
        mode = "development"
        base_url = "http://127.0.0.1:8000/v1"
        model = "local-model"
    return (
        header
        + f"RCAG_ENV={mode}\n"
        + "# Bearer token: 24+ characters in development, 32+ characters in production.\n"
        + "# Generate with: python -c \"import secrets; print(secrets.token_urlsafe(48))\"\n"
        + "RCAG_SERVE_TOKEN=\n"
        + "# 32 lowercase hex characters, opaque tenant identifier.\n"
        + "RCAG_SERVE_TENANT=0123456789abcdef0123456789abcdef\n"
        + f"RCAG_LLM_BASE_URL={base_url}\n"
        + f"RCAG_LLM_MODEL={model}\n"
        + "# Optional name of environment variable containing the provider API key (not the key itself).\n"
        + "# RCAG_LLM_API_KEY_ENV=RCAG_LLM_API_KEY\n"
        + "RCAG_LLM_PROVIDER=openai-compatible\n"
        + "RCAG_EMBEDDING_MODEL=tfidf\n"
        + "# Optional model identity digests recorded in metrics.\n"
        + "# RCAG_LLM_MODEL_DIGEST=sha256:<hex>\n"
        + "# RCAG_EMBEDDING_DIGEST=sha256:<hex>\n"
        + "# Required only when enabling the optional observability profile.\n"
        + "GF_SECURITY_ADMIN_PASSWORD=\n"
    )


def _dockerignore() -> str:
    return (
        ".git\n"
        ".github\n"
        ".venv\n"
        "venv\n"
        "__pycache__\n"
        "*.py[cod]\n"
        ".pytest_cache\n"
        ".mypy_cache\n"
        ".ruff_cache\n"
        "build\n"
        "dist\n"
        "*.egg-info\n"
        ".env\n"
        ".env.*\n"
        "!.env.example\n"
        "!.env.production.example\n"
        "data/\n"
        "*.sqlite3\n"
        "*.sqlite3-*\n"
        "*.jsonl\n"
        "rcag_logs/\n"
        "*.zip\n"
    )


def _gitignore() -> str:
    return (
        "# Secrets: never commit real credentials\n"
        ".env\n"
        ".env.*\n"
        "!.env.example\n"
        "!.env.production.example\n"
        "\n"
        "# Local runtime data and generated artifacts\n"
        "data/\n"
        "*.sqlite3\n"
        "*.sqlite3-*\n"
        "*.jsonl\n"
        "rcag_logs/\n"
        "*.zip\n"
        "\n"
        "# Python and tooling caches\n"
        "__pycache__/\n"
        "*.py[cod]\n"
        "*.egg-info/\n"
        "build/\n"
        "dist/\n"
        ".venv/\n"
        "venv/\n"
        ".pytest_cache/\n"
        ".mypy_cache/\n"
        ".ruff_cache/\n"
    )


def _dockerfile(target: str, version: str) -> str:
    common_header = (
        "# syntax=docker/dockerfile:1\n"
        f"ARG RCAG_VERSION={version}\n"
        "FROM python:3.12-slim AS runtime\n"
        "ARG RCAG_VERSION\n"
        "LABEL org.opencontainers.image.title=\"rcag-export\" \\\n"
        "      org.opencontainers.image.version=\"${RCAG_VERSION}\" \\\n"
        "      org.opencontainers.image.licenses=\"LicenseRef-Proprietary\"\n"
        "ENV PYTHONDONTWRITEBYTECODE=1 \\\n"
        "    PYTHONUNBUFFERED=1 \\\n"
        "    PIP_NO_CACHE_DIR=1 \\\n"
        "    PIP_DISABLE_PIP_VERSION_CHECK=1\n"
    )
    hardening = (
        "RUN groupadd --system --gid 10001 rcag \\\n"
        "    && useradd --system --uid 10001 --gid 10001 --create-home --home-dir /app rcag \\\n"
        "    && mkdir -p /data \\\n"
        "    && chown -R rcag:rcag /data /app\n"
        "WORKDIR /app\n"
        "USER 10001:10001\n"
        "VOLUME [\"/data\"]\n"
    )
    if target == "source":
        return (
            common_header
            + "WORKDIR /app\n"
            + "COPY . /app\n"
            + "RUN python -m pip install --no-cache-dir . \\\n"
            + "    && python -m pip check \\\n"
            + f"    && python -c \"import wiring; print('rcag source export', '{version}')\"\n"
            + hardening
            + "CMD [\"python\", \"-c\", \"import wiring; print('RCAG source export ready')\"]\n"
        )
    if target == "compiled-v1":
        return (
            common_header
            + "WORKDIR /app\n"
            + "# Build requires the rcag distribution declared in requirements.lock to be resolvable\n"
            + "# from a configured package index or local wheelhouse.\n"
            + "COPY requirements.lock ./\n"
            + "RUN python -m pip install --no-cache-dir -r requirements.lock \\\n"
            + "    && python -m pip check\n"
            + "COPY . /app\n"
            + hardening
            + "ENTRYPOINT [\"python\", \"pipeline.py\"]\n"
            + "CMD [\"--help\"]\n"
        )
    if target == "compiled-v2":
        return (
            common_header
            + "WORKDIR /app\n"
            + "# Build requires the rcag distribution declared in requirements.lock to be resolvable\n"
            + "# from a configured package index or local wheelhouse.\n"
            + "COPY requirements.lock ./\n"
            + "RUN python -m pip install --no-cache-dir -r requirements.lock \\\n"
            + "    && python -m pip check\n"
            + "COPY . /app\n"
            + hardening
            + "ENTRYPOINT [\"python\", \"pipeline.py\"]\n"
            + "CMD [\"{}\"]\n"
        )
    raise ValueError(f"Unsupported deployment target: {target}")


def _compose(target: str, version: str) -> str:
    return (
        "name: rcag-export\n"
        "services:\n"
        "  app:\n"
        "    build:\n"
        "      context: .\n"
        "      args:\n"
        f"        RCAG_VERSION: \"{version}\"\n"
        f"    image: rcag-export:{version}\n"
        "    restart: \"no\"\n"
        "    env_file: .env\n"
        "    environment:\n"
        "      RCAG_ENV: ${RCAG_ENV:-development}\n"
        "      RCAG_SERVE_TOKEN: ${RCAG_SERVE_TOKEN:?Set RCAG_SERVE_TOKEN in .env}\n"
        "      RCAG_SERVE_TENANT: ${RCAG_SERVE_TENANT:?Set RCAG_SERVE_TENANT in .env}\n"
        "      RCAG_LLM_BASE_URL: ${RCAG_LLM_BASE_URL:-http://127.0.0.1:8000/v1}\n"
        "      RCAG_LLM_MODEL: ${RCAG_LLM_MODEL:-local-model}\n"
        "      RCAG_LLM_API_KEY_ENV: ${RCAG_LLM_API_KEY_ENV:-}\n"
        "    volumes:\n"
        "      - rcag-data:/data\n"
        "    read_only: true\n"
        "    tmpfs:\n"
        "      - /tmp:rw,noexec,nosuid,size=64m\n"
        "    security_opt:\n"
        "      - no-new-privileges:true\n"
        "    cap_drop:\n"
        "      - ALL\n"
        "    pids_limit: 128\n"
        "    mem_limit: 1g\n"
        "    cpus: 2.0\n"
        "volumes:\n"
        "  rcag-data:\n"
        "    name: rcag-export-data\n"
    )


def _deployment(target: str, version: str) -> str:
    import_command = "import wiring" if target == "source" else "import pipeline"
    start_command = (
        f"{import_command}, time; print('RCAG export ready', flush=True); time.sleep(3600)"
    )
    return (
        "apiVersion: apps/v1\n"
        "kind: Deployment\n"
        "metadata:\n"
        f"  name: {_K8S_APP_NAME}\n"
        "  labels:\n"
        f"    app.kubernetes.io/name: {_K8S_APP_NAME}\n"
        "spec:\n"
        "  replicas: 1\n"
        "  strategy:\n"
        "    type: Recreate\n"
        "  selector:\n"
        "    matchLabels:\n"
        f"      app.kubernetes.io/name: {_K8S_APP_NAME}\n"
        "  template:\n"
        "    metadata:\n"
        "      labels:\n"
        f"        app.kubernetes.io/name: {_K8S_APP_NAME}\n"
        "    spec:\n"
        "      securityContext:\n"
        "        runAsNonRoot: true\n"
        "        runAsUser: 10001\n"
        "        runAsGroup: 10001\n"
        "        fsGroup: 10001\n"
        "      containers:\n"
        "        - name: app\n"
        f"          image: rcag-export:{version}\n"
        "          imagePullPolicy: IfNotPresent\n"
        f"          command: [\"python\", \"-c\", \"{start_command}\"]\n"
        "          envFrom:\n"
        "            - configMapRef:\n"
        f"                name: {_K8S_APP_NAME}-config\n"
        "            - secretRef:\n"
        f"                name: {_K8S_APP_NAME}-secrets\n"
        "          securityContext:\n"
        "            allowPrivilegeEscalation: false\n"
        "            readOnlyRootFilesystem: true\n"
        "            runAsNonRoot: true\n"
        "            capabilities:\n"
        "              drop: [\"ALL\"]\n"
        "          resources:\n"
        "            requests:\n"
        "              cpu: \"100m\"\n"
        "              memory: \"128Mi\"\n"
        "            limits:\n"
        "              cpu: \"1\"\n"
        "              memory: \"512Mi\"\n"
        "          volumeMounts:\n"
        "            - name: data\n"
        "              mountPath: /data\n"
        "          livenessProbe:\n"
        "            exec:\n"
        f"              command: [\"python\", \"-c\", \"{import_command}\"]\n"
        "            initialDelaySeconds: 10\n"
        "            periodSeconds: 30\n"
        "          readinessProbe:\n"
        "            exec:\n"
        f"              command: [\"python\", \"-c\", \"{import_command}\"]\n"
        "            initialDelaySeconds: 5\n"
        "            periodSeconds: 10\n"
        "      volumes:\n"
        "        - name: data\n"
        "          persistentVolumeClaim:\n"
        f"            claimName: {_K8S_APP_NAME}-data\n"
    )


def _configmap() -> str:
    return (
        "apiVersion: v1\n"
        "kind: ConfigMap\n"
        "metadata:\n"
        f"  name: {_K8S_APP_NAME}-config\n"
        "data:\n"
        "  RCAG_ENV: \"production\"\n"
        "  RCAG_LLM_BASE_URL: \"https://llm.example.invalid/v1\"\n"
        "  RCAG_LLM_MODEL: \"replace-with-production-model\"\n"
        "  RCAG_LLM_PROVIDER: \"openai-compatible\"\n"
        "  RCAG_EMBEDDING_MODEL: \"tfidf\"\n"
    )


def _secret_example() -> str:
    return (
        "apiVersion: v1\n"
        "kind: Secret\n"
        "metadata:\n"
        f"  name: {_K8S_APP_NAME}-secrets\n"
        "type: Opaque\n"
        "stringData:\n"
        "  # Replace these placeholders; do not apply this example unchanged.\n"
        "  RCAG_SERVE_TOKEN: \"replace-with-32-or-more-character-token\"\n"
        "  RCAG_SERVE_TENANT: \"0123456789abcdef0123456789abcdef\"\n"
        "  # RCAG_LLM_API_KEY: \"replace-with-provider-key-if-needed\"\n"
    )


def _pvc() -> str:
    return (
        "apiVersion: v1\n"
        "kind: PersistentVolumeClaim\n"
        "metadata:\n"
        f"  name: {_K8S_APP_NAME}-data\n"
        "spec:\n"
        "  accessModes: [\"ReadWriteOnce\"]\n"
        "  resources:\n"
        "    requests:\n"
        "      storage: 1Gi\n"
    )


def _service() -> str:
    return (
        "apiVersion: v1\n"
        "kind: Service\n"
        "metadata:\n"
        f"  name: {_K8S_APP_NAME}\n"
        "  labels:\n"
        f"    app.kubernetes.io/name: {_K8S_APP_NAME}\n"
        "spec:\n"
        "  type: ClusterIP\n"
        "  selector:\n"
        f"    app.kubernetes.io/name: {_K8S_APP_NAME}\n"
        "  ports:\n"
        "    - name: http\n"
        "      port: 8088\n"
        "      targetPort: 8088\n"
        "      # Replace the smoke-check command in deployment.yaml with a service\n"
        "      # entry point that listens on port 8088 before exposing this Service.\n"
    )


def _kustomization() -> str:
    return (
        "apiVersion: kustomize.config.k8s.io/v1beta1\n"
        "kind: Kustomization\n"
        "# Create the real Secret before applying; secret.example.yaml is not listed.\n"
        "resources:\n"
        "  - configmap.yaml\n"
        "  - pvc.yaml\n"
        "  - deployment.yaml\n"
        "  - service.yaml\n"
    )


def deployment_assets(target: str, version: str | None = None) -> dict[str, bytes]:
    """Return deterministic relative-path -> bytes deployment assets for a target."""
    if target not in _DEPLOYMENT_TARGETS:
        raise ValueError(f"Unsupported deployment target: {target}")
    resolved_version = version or __version__
    contents = {
        "Dockerfile": _dockerfile(target, resolved_version),
        ".dockerignore": _dockerignore(),
        ".gitignore": _gitignore(),
        ".env.example": _env_example(production=False),
        ".env.production.example": _env_example(production=True),
        "compose.yaml": _compose(target, resolved_version),
        "deploy/k8s/deployment.yaml": _deployment(target, resolved_version),
        "deploy/k8s/service.yaml": _service(),
        "deploy/k8s/configmap.yaml": _configmap(),
        "deploy/k8s/secret.example.yaml": _secret_example(),
        "deploy/k8s/pvc.yaml": _pvc(),
        "deploy/k8s/kustomization.yaml": _kustomization(),
    }
    return {name: text.encode("utf-8") for name, text in contents.items()}


def deployment_readme_section(target: str) -> str:
    """Markdown deployment notes appended to exported README files."""
    if target == "source":
        runtime_note = (
            "The image installs this editable source export with `python -m pip install .`.\n"
            "Its default command is an import smoke check (`import wiring`); replace it with\n"
            "your own service entry point when deploying selected processors as a service.\n"
        )
    else:
        runtime_note = (
            "The image installs the declared `requirements.lock` runtime and copies the\n"
            "compiled artifact. Build it with the declared `rcag` distribution available from\n"
            "a configured package index or local wheelhouse. Override the entrypoint/arguments\n"
            "to run `index` or `query` jobs.\n"
        )
    return (
        "\n## Deployment scaffolding\n\n"
        "This package includes deployment templates: `Dockerfile`, `.dockerignore`,\n"
        "`.gitignore`, `.env.example`, `.env.production.example`, `compose.yaml`, and\n"
        "`deploy/k8s/` (Deployment, Service, ConfigMap, Secret example, PVC, and kustomization).\n\n"
        + runtime_note
        + "\n"
        "- Copy `.env.example` to `.env` and set unique credentials. Never commit `.env`.\n"
        "- `RCAG_ENV=development` keeps local defaults. `RCAG_ENV=production` requires\n"
        "  explicit `RCAG_LLM_BASE_URL` and `RCAG_LLM_MODEL` values and 32+ character\n"
        "  bearer tokens; use `.env.production.example` as the production template.\n"
        "- `docker compose --env-file .env config` validates the Compose file, and\n"
        "  `docker compose up --build` builds the local `Dockerfile`.\n"
        "- For Kubernetes, edit `deploy/k8s/configmap.yaml`, create the Secret from\n"
        "  `deploy/k8s/secret.example.yaml` with real values, then apply\n"
        "  `kubectl apply -k deploy/k8s`. The Deployment runs as non-root with a\n"
        "  read-only root filesystem, dropped capabilities, resource limits, probes,\n"
        "  and a persistent `/data` volume.\n"
        "- These files are scaffolding. Container builds, Kubernetes scheduling, TLS\n"
        "  termination, and secret-manager integration must be validated in your target\n"
        "  environment.\n"
    )
