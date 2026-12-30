"""Production model monitoring, API/latency telemetry, and ground-truth feedback service."""

from __future__ import annotations

import asyncio
import json
import threading
from collections import Counter, deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import get_settings
from backend.app.database.redis_client import redis_service
from backend.app.models.entities import (
    FraudAlert,
    FraudPrediction,
    MLModel,
    Transaction,
)
from backend.app.services.audit_service import record_audit_log
from ml.inference.risk_engine import FraudInferenceEngine
from ml.mlops.monitoring import (
    ModelMonitoringEngine,
    compute_labeled_performance,
    compute_prediction_distribution,
)

_TELEMETRY_LOCK = threading.Lock()
_API_LATENCIES: deque[float] = deque(maxlen=1000)
_INFERENCE_LATENCIES: deque[float] = deque(maxlen=500)
_STATUS_COUNTS: Counter[int] = Counter()
_API_ERRORS: deque[dict[str, Any]] = deque(maxlen=30)


def reset_telemetry() -> None:
    """Clear in-process latency and API error buffers (used in deterministic tests)."""
    with _TELEMETRY_LOCK:
        _API_LATENCIES.clear()
        _INFERENCE_LATENCIES.clear()
        _STATUS_COUNTS.clear()
        _API_ERRORS.clear()


def record_api_telemetry(method: str, path: str, status_code: int, duration_ms: float) -> None:
    """Record live HTTP response status codes, latency samples, and error traces."""
    with _TELEMETRY_LOCK:
        _API_LATENCIES.append(float(duration_ms))
        _STATUS_COUNTS[int(status_code)] += 1
        if int(status_code) >= 400:
            _API_ERRORS.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "method": method,
                    "path": path,
                    "status_code": int(status_code),
                    "duration_ms": round(float(duration_ms), 2),
                }
            )


def record_inference_latency(duration_ms: float) -> None:
    """Record live ML + behavioural + SHAP inference latency (ms)."""
    with _TELEMETRY_LOCK:
        _INFERENCE_LATENCIES.append(float(duration_ms))


def _latency_summary(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {
            "count": 0,
            "avg_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "count": len(samples),
        "avg_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.quantile(arr, 0.50)), 2),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 2),
        "p99_ms": round(float(np.quantile(arr, 0.99)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def get_telemetry_snapshot() -> dict[str, Any]:
    """Return real observed latency & API error metrics without fabricating counts."""
    with _TELEMETRY_LOCK:
        api_samples = list(_API_LATENCIES)
        inf_samples = list(_INFERENCE_LATENCIES)
        status_counts = dict(sorted(_STATUS_COUNTS.items()))
        recent_errors = list(reversed(_API_ERRORS))

    total_requests = sum(status_counts.values())
    c4xx = sum(cnt for code, cnt in status_counts.items() if 400 <= code < 500)
    c5xx = sum(cnt for code, cnt in status_counts.items() if code >= 500)
    err_total = c4xx + c5xx

    return {
        "latency_telemetry": {
            "api_latency_ms": _latency_summary(api_samples),
            "inference_latency_ms": _latency_summary(inf_samples),
        },
        "api_error_telemetry": {
            "api_requests_total": total_requests,
            "api_4xx_count": c4xx,
            "api_5xx_count": c5xx,
            "api_error_count": err_total,
            "api_error_rate": round(err_total / total_requests, 5) if total_requests > 0 else 0.0,
            "api_5xx_rate": round(c5xx / total_requests, 5) if total_requests > 0 else 0.0,
            "status_code_counts": {str(k): v for k, v in status_counts.items()},
            "recent_api_errors": recent_errors,
        },
    }


async def record_ground_truth_label(
    db: AsyncSession,
    *,
    transaction_id: str,
    actual_is_fraud: bool,
    label_source: str,
    actor_email: str,
    actor_role: str,
    user_id: int | None = None,
    notes: str | None = None,
    client_ip: str | None = None,
    commit: bool = True,
) -> dict[str, Any]:
    """Record verified ground-truth outcome for delayed recall and false-positive monitoring."""
    tx = (
        await db.execute(select(Transaction).where(Transaction.transaction_id == transaction_id))
    ).scalar_one_or_none()
    if tx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction '{transaction_id}' not found.",
        )

    now = datetime.now(timezone.utc)
    tx.actual_is_fraud = bool(actual_is_fraud)
    tx.labeled_at = now
    tx.label_source = label_source.strip()

    await record_audit_log(
        db,
        actor_email=actor_email,
        actor_role=actor_role,
        user_id=user_id,
        action="GROUND_TRUTH_LABEL_RECORDED",
        resource_type="transaction",
        resource_id=transaction_id,
        details={
            "actual_is_fraud": bool(actual_is_fraud),
            "label_source": label_source.strip(),
            "notes": notes,
        },
        ip_address=client_ip,
    )
    if commit:
        await db.commit()
    await redis_service.delete("models:performance")

    return {
        "transaction_id": tx.transaction_id,
        "actual_is_fraud": tx.actual_is_fraud,
        "label_source": tx.label_source,
        "labeled_at": now.isoformat(),
    }


async def build_comprehensive_monitoring_report(
    db: AsyncSession,
    inference_engine: FraudInferenceEngine,
) -> dict[str, Any]:
    """Assemble live prediction distribution, drift, latency, API errors, and labeled recall/FPR."""
    settings = get_settings()
    ref_path = settings.model_artifacts_dir / "reference_stats.json"
    ref_stats = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None

    # Active DB model metadata (use .scalars().first() so multiple historical rows cannot crash monitoring)
    active_row = (
        await db.execute(
            select(MLModel)
            .where(MLModel.approval_status == "approved_active")
            .order_by(desc(MLModel.approved_at), desc(MLModel.created_at))
            .limit(1)
        )
    ).scalars().first()

    active_model_meta: dict[str, Any] = {}
    baseline_metrics: dict[str, Any] | None = None
    try:
        eng_meta = inference_engine.get_model_metadata()
        baseline_metrics = eng_meta.get("metrics")
        active_model_meta = {
            "loaded": True,
            "model_id": active_row.id if active_row else None,
            "model_name": active_row.model_name if active_row else eng_meta.get("model_name"),
            "model_version": active_row.model_version if active_row else eng_meta.get("model_version"),
            "approval_status": active_row.approval_status if active_row else "approved_active",
            "mlflow_run_id": active_row.mlflow_run_id if active_row else None,
            "decision_threshold": eng_meta.get("decision_threshold"),
            "baseline_metrics": baseline_metrics,
        }
    except Exception as exc:
        active_model_meta = {"loaded": False, "error": str(exc)}

    # Load recent transactions & predictions for distribution, drift, and labeled outcomes
    rows = (
        await db.execute(
            select(Transaction, FraudPrediction)
            .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
            .order_by(desc(Transaction.timestamp))
            .limit(1000)
        )
    ).all()

    pred_dicts: list[dict[str, Any]] = []
    feature_dicts: list[dict[str, Any]] = []
    labeled_records: list[dict[str, Any]] = []

    for tx, pred in rows:
        pred_dicts.append(
            {
                "fraud_probability": pred.fraud_probability,
                "risk_score": pred.risk_score,
                "risk_category": pred.risk_category,
                "is_fraud_predicted": pred.is_fraud_predicted,
                "prediction_confidence": pred.prediction_confidence,
            }
        )
        if tx.engineered_features:
            feature_dicts.append(tx.engineered_features)
        if tx.actual_is_fraud is not None:
            labeled_records.append(
                {
                    "transaction_id": tx.transaction_id,
                    "actual_is_fraud": bool(tx.actual_is_fraud),
                    "is_fraud_predicted": bool(pred.is_fraud_predicted),
                    "fraud_probability": float(pred.fraud_probability),
                }
            )

    def _compute_cpu_metrics() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        pred_dist = compute_prediction_distribution(pred_dicts)
        live_df = pd.DataFrame(feature_dicts) if feature_dicts else pd.DataFrame()
        monitor_engine = ModelMonitoringEngine()
        d_rep = monitor_engine.evaluate_drift(ref_stats, live_df, min_samples=15)
        chron_probs = [float(p["fraud_probability"]) for p in reversed(pred_dicts)]
        chron_labeled = list(reversed(labeled_records))
        chron_errors = [
            abs(float(r["fraud_probability"]) - (1.0 if r["actual_is_fraud"] else 0.0))
            for r in chron_labeled
        ]
        c_drift = monitor_engine.evaluate_concept_drift(chron_probs, chron_errors)
        lbl_perf = compute_labeled_performance(
            chron_labeled, baseline_metrics=baseline_metrics
        )
        return pred_dist, d_rep, c_drift, lbl_perf

    prediction_distribution, drift_report, concept_drift, labeled_performance = await asyncio.to_thread(
        _compute_cpu_metrics
    )
    monitor_engine = ModelMonitoringEngine()

    # Bounded SQL GROUP BY alert disposition counts (never loads full alerts table into RAM)
    alert_grouped = (
        await db.execute(select(FraudAlert.status, func.count(FraudAlert.id)).group_by(FraudAlert.status))
    ).all()
    alert_status_counts: dict[str, int] = {str(st): int(cnt) for st, cnt in alert_grouped}
    total_alerts = sum(alert_status_counts.values())
    confirmed_fraud = alert_status_counts.get("simulated_blocked", 0)
    cleared_false = alert_status_counts.get("approved_genuine", 0) + alert_status_counts.get(
        "dismissed", 0
    )
    reviewed_total = confirmed_fraud + cleared_false + alert_status_counts.get("escalated", 0)
    alert_review_outcomes = {
        "total_alerts": total_alerts,
        "open_alerts": alert_status_counts.get("open", 0),
        "simulated_blocked": confirmed_fraud,
        "approved_genuine": alert_status_counts.get("approved_genuine", 0),
        "dismissed": alert_status_counts.get("dismissed", 0),
        "escalated": alert_status_counts.get("escalated", 0),
        "reviewed_total": reviewed_total,
        "reviewed_false_alert_rate": (
            round(cleared_false / reviewed_total, 4) if reviewed_total > 0 else None
        ),
    }

    telemetry = get_telemetry_snapshot()
    health_alerts = monitor_engine.build_health_alerts(
        drift_report=drift_report,
        latency_telemetry=telemetry["latency_telemetry"],
        api_error_telemetry=telemetry["api_error_telemetry"],
        labeled_performance=labeled_performance,
    )
    if concept_drift.get("concept_drift_detected"):
        health_alerts.append(
            {
                "severity": "high",
                "category": "concept_drift",
                "title": "Page-Hinkley Concept Drift Signal Detected",
                "detail": "Chronological prediction or residual error stream shifted; review recent transactions and consider approved retraining.",
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "active_model": active_model_meta,
        "prediction_distribution": prediction_distribution,
        "data_and_feature_drift": drift_report,
        "concept_drift": concept_drift,
        "latency_telemetry": telemetry["latency_telemetry"],
        "api_error_telemetry": telemetry["api_error_telemetry"],
        "labeled_performance": labeled_performance,
        "alert_review_outcomes": alert_review_outcomes,
        "health_alerts": health_alerts,
    }
