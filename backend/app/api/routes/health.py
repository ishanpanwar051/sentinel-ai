"""System health endpoint checking PostgreSQL, Redis, ML inference engine, and MLflow."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_inference_engine_dep
from backend.app.core.config import get_settings
from backend.app.database.redis_client import redis_service
from backend.app.database.session import get_db
from backend.app.schemas.contracts import HealthResponse
from ml.inference.risk_engine import FraudInferenceEngine

router = APIRouter(tags=["System Health"])
logger = logging.getLogger("sentinel.health")


@router.get("/health", response_model=HealthResponse)
async def health_check(
    db: AsyncSession = Depends(get_db),
    engine: FraudInferenceEngine = Depends(get_inference_engine_dep),
) -> HealthResponse:
    """Inspect real live connectivity and readiness across DB, Redis, ML engine, and MLflow."""
    settings = get_settings()

    # 1. Database probe
    db_ok = False
    db_detail = "unknown"
    db_dialect = "sqlite" if settings.database_url.startswith("sqlite") else "postgresql"
    try:
        await db.execute(text("SELECT 1"))
        db_ok = True
        db_detail = "connected"
    except Exception as exc:
        logger.warning("Health check database probe failed: %s", exc)
        db_detail = "database_connection_error"

    # 2. Redis probe
    await redis_service.ping()
    redis_stat = redis_service.status

    # 3. ML Engine probe (public health endpoint exposes concise status only; no local paths or curve dumps)
    ml_ok = False
    ml_meta: dict = {}
    try:
        raw_meta = engine.get_model_metadata()
        integ = raw_meta.get("integrity") or {}
        ml_meta = {
            "model_name": raw_meta.get("model_name"),
            "model_version": raw_meta.get("model_version"),
            "shadow_model_name": raw_meta.get("shadow_model_name"),
            "is_calibrated": raw_meta.get("is_calibrated"),
            "integrity_status": integ.get("status"),
        }
        ml_ok = True
    except Exception as exc:
        logger.warning("Health check ML engine probe failed: %s", exc)
        ml_meta = {"error": "model_unavailable"}

    # 4. MLflow tracking URI probe (supports local SQLite store or HTTP MLflow Server)
    mlflow_uri = settings.mlflow_tracking_uri
    mlflow_ok = False
    mlflow_mode = "sqlite_file"
    mlflow_detail = "ready"
    if mlflow_uri.startswith("sqlite:///"):
        db_path = mlflow_uri.replace("sqlite:///", "", 1)
        mlflow_ok = Path(db_path).exists()
        mlflow_detail = "sqlite_store_present" if mlflow_ok else "sqlite_store_missing"
    elif mlflow_uri.startswith(("http://", "https://")):
        mlflow_mode = "http_server"
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{mlflow_uri.rstrip('/')}/health")
            mlflow_ok = resp.status_code < 400
            mlflow_detail = f"http_{resp.status_code}"
        except Exception as exc:
            logger.warning("Health check MLflow HTTP probe failed: %s", exc)
            mlflow_ok = False
            mlflow_detail = "http_unreachable"
    else:
        mlflow_mode = "custom_uri"
        mlflow_ok = True
        mlflow_detail = "configured"

    overall = "healthy" if (db_ok and ml_ok) else "degraded"
    return HealthResponse(
        status=overall,
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        demo_mode=settings.demo_mode,
        database={"connected": db_ok, "dialect": db_dialect, "detail": db_detail},
        redis=redis_stat,
        ml_engine={"loaded": ml_ok, **ml_meta},
        mlflow={
            "mode": mlflow_mode,
            "store_ready": mlflow_ok,
            "detail": mlflow_detail,
        },
        timestamp=datetime.now(timezone.utc),
    )
