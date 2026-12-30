"""Transaction scoring, persistence, alert generation, and audit orchestration service."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import get_settings
from backend.app.core.policy import classify_5tier, load_risk_policy
from backend.app.database.redis_client import redis_service
from backend.app.models.entities import FraudAlert, FraudPrediction, Transaction
from backend.app.schemas.contracts import (
    TransactionAnalysisResponse,
    TransactionAnalyzeRequest,
    TransactionRecordSummary,
)
from backend.app.services.audit_service import record_audit_log
from backend.app.services.behavioural_service import (
    load_customer_history_state,
    upsert_customer_profile_after_tx,
)
from backend.app.services.monitoring_service import record_inference_latency
from ml.graph.service import graph_service
from ml.inference.risk_engine import FraudInferenceEngine

_inference_engine: FraudInferenceEngine | None = None


def get_inference_engine() -> FraudInferenceEngine:
    global _inference_engine
    if _inference_engine is None:
        settings = get_settings()
        bundle_path = settings.model_artifacts_dir / "sentinel_model_bundle.joblib"
        _inference_engine = FraudInferenceEngine(bundle_path=bundle_path)
    return _inference_engine


async def analyze_and_persist_transaction(
    db: AsyncSession,
    payload: TransactionAnalyzeRequest,
    actor_email: str,
    actor_role: str,
    user_id: int | None = None,
    client_ip: str | None = None,
    inference_engine: FraudInferenceEngine | None = None,
) -> TransactionAnalysisResponse:
    """Run causal behavioural profiling, ML inference, SHAP, DB persistence, and alerting."""
    existing = (
        await db.execute(
            select(Transaction).where(Transaction.transaction_id == payload.transaction_id)
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Transaction '{payload.transaction_id}' has already been analyzed.",
        )

    tx_dict: dict[str, Any] = payload.model_dump()
    inline_prev = [item.model_dump() for item in payload.previous_transactions]

    # 1. Load causal customer history strictly before current tx timestamp
    history_state = await load_customer_history_state(
        db=db,
        customer_code=payload.customer_id,
        current_timestamp=payload.timestamp,
        inline_previous=inline_prev,
    )

    # 2. Load active configurable risk policy and run ML + SHAP off event loop thread
    active_policy = load_risk_policy()
    engine = inference_engine or get_inference_engine()
    try:
        pred = await asyncio.to_thread(
            engine.predict_transaction,
            tx_dict,
            history_state=history_state,
            skip_shap=payload.skip_shap,
            include_counterfactuals=payload.include_counterfactuals,
            risk_band_overrides=(active_policy["low_max"], active_policy["high_max"]),
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    tier5 = classify_5tier(int(pred["risk_score"]), active_policy)
    if "inference_latency_ms" in pred:
        record_inference_latency(float(pred["inference_latency_ms"]))

    # 3. Update / create customer profile AFTER prediction (preventing target/feature leakage)
    customer = await upsert_customer_profile_after_tx(db, payload.customer_id, tx_dict)

    # 4. Persist Transaction
    eng_features = pred["engineered_features"]
    tx_row = Transaction(
        transaction_id=payload.transaction_id,
        customer_pk=customer.id,
        customer_code=payload.customer_id,
        amount=float(payload.amount),
        timestamp=payload.timestamp,
        merchant_id=payload.merchant_id,
        merchant_category=str(eng_features.get("merchant_category", "retail")),
        payment_method=payload.payment_method,
        device_info=payload.device_info,
        device_type=str(eng_features.get("device_type", "unknown")),
        location=payload.location,
        ip_address=payload.ip_address,
        status=payload.tx_status,
        is_synthetic_demo=payload.is_synthetic_demo,
        engineered_features=eng_features,
    )
    db.add(tx_row)
    await db.flush()

    # 5. Persist FraudPrediction
    pred_row = FraudPrediction(
        transaction_pk=tx_row.id,
        transaction_id=payload.transaction_id,
        model_name=pred["model_name"],
        model_version=pred["model_version"],
        fraud_probability=pred["fraud_probability"],
        is_probability_calibrated=pred["is_probability_calibrated"],
        calibration_method=pred["calibration_method"],
        anomaly_score=pred["anomaly_score"],
        risk_score=pred["risk_score"],
        risk_category=pred["risk_category"],
        is_fraud_predicted=pred["is_fraud_predicted"],
        decision_threshold=pred["decision_threshold"],
        prediction_confidence=pred["prediction_confidence"],
        risk_factors=pred["risk_factors"],
        shap_explanation=pred["shap_explanation"],
        behavioural_analysis=pred["behavioural_analysis"],
        explanation_summary=pred["explanation_summary"],
    )
    db.add(pred_row)
    await db.flush()

    # 6. Create FraudAlert using the active configurable risk policy (simulated blocking requires human approval)
    alert_created = False
    alert_id: int | None = None
    if pred["risk_score"] > active_policy["low_max"] or pred["is_fraud_predicted"]:
        alert_row = FraudAlert(
            transaction_pk=tx_row.id,
            prediction_pk=pred_row.id,
            transaction_id=payload.transaction_id,
            customer_code=payload.customer_id,
            risk_score=pred["risk_score"],
            risk_category=pred["risk_category"],
            status="open",
            requires_human_approval=True,
        )
        db.add(alert_row)
        await db.flush()
        alert_created = True
        alert_id = alert_row.id

    await record_audit_log(
        db,
        actor_email=actor_email,
        actor_role=actor_role,
        user_id=user_id,
        action="ANALYZE_TRANSACTION",
        resource_type="transaction",
        resource_id=payload.transaction_id,
        details={
            "risk_score": pred["risk_score"],
            "risk_category": pred["risk_category"],
            "fraud_probability": pred["fraud_probability"],
            "alert_created": alert_created,
        },
        ip_address=client_ip,
    )
    await db.commit()

    # Invalidate overview analytics & graph caches
    await redis_service.delete("analytics:overview")
    graph_service.invalidate()

    return TransactionAnalysisResponse(
        transaction_id=payload.transaction_id,
        customer_id=payload.customer_id,
        amount=float(payload.amount),
        timestamp=payload.timestamp,
        merchant_id=payload.merchant_id,
        payment_method=payload.payment_method,
        device_info=payload.device_info,
        location=payload.location,
        ip_address=payload.ip_address,
        status=tx_row.status,
        is_synthetic_demo=payload.is_synthetic_demo,
        fraud_probability=pred["fraud_probability"],
        is_probability_calibrated=pred["is_probability_calibrated"],
        calibration_method=pred["calibration_method"],
        anomaly_score=pred["anomaly_score"],
        risk_score=pred["risk_score"],
        risk_category=pred["risk_category"],
        risk_tier_5=tier5["tier"],
        policy_action=tier5["action"],
        risk_score_is_calibrated_probability=pred["risk_score_is_calibrated_probability"],
        risk_score_note=pred["risk_score_note"],
        prediction_result=pred["prediction_result"],
        is_fraud_predicted=pred["is_fraud_predicted"],
        decision_threshold=pred["decision_threshold"],
        prediction_confidence=pred["prediction_confidence"],
        confidence_band=pred["confidence_band"],
        recommended_action=pred["decision"]["recommended_action"],
        model_name=pred["model_name"],
        model_version=pred["model_version"],
        risk_factors=pred["risk_factors"],
        explanation_summary=pred["explanation_summary"],
        shap_explanation=pred["shap_explanation"],
        behavioural_analysis=pred["behavioural_analysis"],
        model_disagreement=pred.get("model_disagreement"),
        uncertainty=pred.get("uncertainty"),
        counterfactuals=pred.get("counterfactuals"),
        alert_created=alert_created,
        alert_id=alert_id,
        analyzed_at=pred_row.created_at,
    )


def serialize_transaction_summary(row: Transaction) -> TransactionRecordSummary:
    """Serialize a persisted Transaction (with optional prediction) into an API summary."""
    pred = row.prediction
    return TransactionRecordSummary(
        transaction_id=row.transaction_id,
        customer_id=row.customer_code,
        amount=row.amount,
        timestamp=row.timestamp,
        merchant_id=row.merchant_id,
        merchant_category=row.merchant_category,
        payment_method=row.payment_method,
        device_info=row.device_info,
        location=row.location,
        ip_address=row.ip_address,
        status=row.status,
        is_synthetic_demo=row.is_synthetic_demo,
        fraud_probability=pred.fraud_probability if pred else None,
        risk_score=pred.risk_score if pred else None,
        risk_category=pred.risk_category if pred else None,
        is_fraud_predicted=pred.is_fraud_predicted if pred else None,
        prediction_confidence=pred.prediction_confidence if pred else None,
        explanation_summary=pred.explanation_summary if pred else None,
    )
