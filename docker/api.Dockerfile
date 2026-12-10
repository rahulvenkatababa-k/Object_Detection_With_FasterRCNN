# syntax=docker/dockerfile:1

# Builder and runtime MUST use the same Python image: the venv points at its python binary.
ARG PYTHON_IMAGE=python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# Stage 1: builder
FROM ${PYTHON_IMAGE} AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# 1) Dependencies only. Cached until pyproject.toml or uv.lock change.
#    --no-default-groups: runtime dependencies only (no dev/train/ui).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-default-groups

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups

# Stage 2: runtime
FROM ${PYTHON_IMAGE} AS runtime

# The base image is pinned by digest (reproducible), so it can predate Debian security fixes.
# Apply them at build time; Trivy in CI verifies nothing fixable is left.
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*

# Fixed numeric UID/GID so Kubernetes can verify "not root"
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY build/model/ /app/model/

#  setup_logging writes its rotating log file under ROOT_DIR/logs
RUN mkdir -p /app/logs && chown app:app /app/logs

# SCORE_THRESHOLD: it comes from /app/model/model_info.json
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/app/model/best_model.pt \
    DEVICE=cpu \
    LOG_FORMAT=json

USER app
EXPOSE 8080

# Docker-level health
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=3s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ready', timeout=3)"]

CMD ["uvicorn", "object_detection_with_fasterrcnn.api.server:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]