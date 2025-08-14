# syntax=docker/dockerfile:1

############################
# Base image (common bits)
############################
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Minimal OS deps; curl is used by the container HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Non-root user
RUN useradd -m -u 10001 appuser
WORKDIR /app

############################
# Deps layer
############################
FROM base AS deps
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

############################
# Final runtime image
############################
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
    # PATH="/usr/local/bin:${PATH}"

# curl for HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Same non-root user
RUN useradd -m -u 10001 appuser
WORKDIR /app

# Bring in the installed site-packages and uvicorn from deps layer
COPY --from=deps /usr/local/lib/python3.12 /usr/local/lib/python3.12
COPY --from=deps /usr/local/bin /usr/local/bin

# App code + models (models also mounted by compose at runtime)
COPY ml_project ./ml_project
COPY models ./models

USER appuser
EXPOSE 8000

# Container healthcheck -> /readyz
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD curl -fsS http://127.0.0.1:8000/readyz || exit 1

# 2 workers is plenty for this small model; tweak via env if you like
ENV UVICORN_WORKERS=2
CMD ["bash","-lc","python -m uvicorn ml_project.src.app:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-2}"]
