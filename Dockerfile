# syntax=docker/dockerfile:1

ARG RCAG_VERSION=2.15.0

FROM python:3.12-slim AS runtime

ARG RCAG_VERSION
LABEL org.opencontainers.image.title="rcag" \
      org.opencontainers.image.version="${RCAG_VERSION}" \
      org.opencontainers.image.licenses="LicenseRef-Proprietary"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /src

# Install the package from source so the runtime image does not ship the
# build tree on PYTHONPATH. RCAG.py is the declared compatibility module.
COPY pyproject.toml README.md License.md ./
COPY RCAG.py ./RCAG.py
COPY rcag ./rcag
RUN python -m pip install --no-cache-dir . \
    && python -m pip check \
    && python -c "import rcag, RCAG; print('rcag', rcag.__version__)"

# Non-root runtime user with a writable data root only.
RUN groupadd --system --gid 10001 rcag \
    && useradd --system --uid 10001 --gid 10001 --create-home --home-dir /app rcag \
    && mkdir -p /data \
    && chown -R rcag:rcag /data

WORKDIR /app
USER 10001:10001

EXPOSE 8088
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=3s --retries=3 --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8088/healthz', timeout=2).read()"

# Bind all container interfaces; the container network is the boundary and
# Compose publishes the port on host loopback only.
CMD ["rcag", "serve", "--root", "/data", "--port", "8088", "--host", "0.0.0.0", "--allow-remote-bind"]
