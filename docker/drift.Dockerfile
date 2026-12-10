# syntax=docker/dockerfile:1
ARG PYTHON_IMAGE=python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
# Only the monitoring group: no project dependencies, so no torch.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --only-group monitoring --no-install-project

FROM ${PYTHON_IMAGE} AS runtime
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY src/ /app/src/
RUN mkdir -p /app/logs && chown app:app /app/logs

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    DRIFT_OUT_DIR=/tmp/drift \
    LOG_FORMAT=json

# Build fails if a dependency is missing OR if torch/cv2 sneak back in.
RUN python -c "import sys, object_detection_with_fasterrcnn.monitoring.run_drift_check; bad=[m for m in ('torch','torchvision','cv2') if m in sys.modules]; assert not bad, bad"

USER app
ENTRYPOINT ["python", "-m", "object_detection_with_fasterrcnn.monitoring.run_drift_check"]