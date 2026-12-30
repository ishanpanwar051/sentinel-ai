# syntax=docker/dockerfile:1

# Stage 1: Build isolated MLflow tracking & model registry runtime
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip && pip install "mlflow>=2.18.0,<4.0.0"


# Stage 2: Minimal non-root MLflow tracking server
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 sentinel \
    && useradd --uid 10001 --gid sentinel --shell /bin/sh --create-home sentinel \
    && mkdir -p /app/mlruns/artifacts \
    && chown -R sentinel:sentinel /app

COPY --from=builder /opt/venv /opt/venv

USER sentinel

EXPOSE 5000

HEALTHCHECK --interval=20s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -f http://localhost:5000/health || exit 1

CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 --workers 1 --backend-store-uri sqlite:////app/mlruns/mlflow.db --serve-artifacts --artifacts-destination /app/mlruns/artifacts --allowed-hosts \"${MLFLOW_ALLOWED_HOSTS:-localhost:5000,127.0.0.1:5000,mlflow:5000,mlflow}\""]
