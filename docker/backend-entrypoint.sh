#!/bin/sh
set -e

echo "[SentinelAI] Waiting cleanly for dependencies and running database migrations..."
alembic -c backend/alembic.ini upgrade head

MODELS_DIR="${MODEL_ARTIFACTS_DIR:-/app/models}"
BUNDLE_FILE="${MODELS_DIR}/sentinel_model_bundle.joblib"

if [ ! -f "$BUNDLE_FILE" ]; then
    echo "[SentinelAI] Model bundle not found at ${BUNDLE_FILE}; training lightweight bootstrap baseline..."
    python -m ml.training.train_pipeline --dataset operational --n-synthetic 4000
else
    echo "[SentinelAI] Verified trained model bundle at ${BUNDLE_FILE}."
fi

echo "[SentinelAI] Starting API server..."
exec "$@"
