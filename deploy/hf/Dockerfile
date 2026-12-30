FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_ALLOW_FILE_STORE=true \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    HF_HOME=/app/data/hf_cache \
    DATABASE_URL=sqlite+aiosqlite:////app/data/sentinel_hf.db \
    MLFLOW_TRACKING_URI=sqlite:////app/data/mlflow.db \
    MODEL_ARTIFACTS_DIR=/app/models \
    ENVIRONMENT=development \
    DEMO_MODE=true \
    SEED_DEMO_USERS=true \
    CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:8501,http://127.0.0.1:8501 \
    CORS_ORIGIN_REGEX=^https://sentinel-ai.*\.vercel\.app$

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user

COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt && rm -f /tmp/requirements.txt

COPY backend /app/backend
COPY ml /app/ml
COPY scripts /app/scripts
COPY docs/policies /app/docs/policies
COPY models /app/models
COPY entrypoint.sh /app/entrypoint.sh

RUN mkdir -p /app/data /app/mlruns /app/reports \
    && sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh \
    && chown -R user:user /app

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/api/v1/health || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
