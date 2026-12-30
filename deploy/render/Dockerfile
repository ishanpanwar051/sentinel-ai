FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_ALLOW_FILE_STORE=true \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 sentinel

COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && pip install -r /tmp/requirements.txt && rm -f /tmp/requirements.txt

COPY backend /app/backend
COPY ml /app/ml
COPY scripts/seed_demo_data.py /app/scripts/seed_demo_data.py
COPY scripts/__init__.py /app/scripts/__init__.py
COPY docs/policies /app/docs/policies
COPY models/sentinel_model_bundle.joblib /app/models/sentinel_model_bundle.joblib
COPY models/manifest.json /app/models/manifest.json
COPY models/model_comparison.json /app/models/model_comparison.json
COPY models/global_shap_importance.json /app/models/global_shap_importance.json
COPY models/eda_summary.json /app/models/eda_summary.json
COPY models/reference_stats.json /app/models/reference_stats.json
COPY models/versions/v20261225.115243 /app/models/versions/v20261225.115243
COPY deploy/render/entrypoint.sh /app/entrypoint.sh

RUN mkdir -p /app/data /app/mlruns /app/reports \
    && sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh \
    && chown -R sentinel:sentinel /app

USER sentinel

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
