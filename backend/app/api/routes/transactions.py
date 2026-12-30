"""Real-time transaction analysis, batch scoring, and transaction history endpoints."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    get_current_user,
    get_inference_engine_dep,
    require_roles,
)
from backend.app.core.policy import classify_5tier, load_risk_policy
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.core.security import UserRole
from backend.app.database.repositories import TransactionRepository
from backend.app.database.session import get_db
from backend.app.models.entities import FraudAlert, User
from backend.app.schemas.contracts import (
    BatchAnalysisResponse,
    TransactionAnalysisResponse,
    TransactionAnalyzeRequest,
    TransactionBatchRequest,
    TransactionListResponse,
)
from backend.app.services.prediction_service import (
    analyze_and_persist_transaction,
    serialize_transaction_summary,
)
from ml.inference.decision_engine import derive_decision_labels
from ml.inference.risk_engine import FraudInferenceEngine
from ml.inference.scoring import classify_confidence_band

router = APIRouter(prefix="/transactions", tags=["Transactions & Real-Time Scoring"])


@router.post(
    "/analyze",
    response_model=TransactionAnalysisResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def analyze_transaction(
    payload: TransactionAnalyzeRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
    inference_engine: FraudInferenceEngine = Depends(get_inference_engine_dep),
) -> TransactionAnalysisResponse:
    """Analyze a single financial transaction in real time with ML, Behavioural Profiling, and SHAP."""
    client_ip = request.client.host if request.client else None
    return await analyze_and_persist_transaction(
        db=db,
        payload=payload,
        actor_email=current_user.email,
        actor_role=current_user.role,
        user_id=current_user.id,
        client_ip=client_ip,
        inference_engine=inference_engine,
    )


@router.post(
    "/batch",
    response_model=BatchAnalysisResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def analyze_transaction_batch(
    payload: TransactionBatchRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
    inference_engine: FraudInferenceEngine = Depends(get_inference_engine_dep),
) -> BatchAnalysisResponse:
    """Analyze a batch of transactions chronologically (causal behavioural update per transaction)."""
    client_ip = request.client.host if request.client else None
    ordered_txs = sorted(payload.transactions, key=lambda t: t.timestamp)
    results: list[TransactionAnalysisResponse] = []
    for tx in ordered_txs:
        res = await analyze_and_persist_transaction(
            db=db,
            payload=tx,
            actor_email=current_user.email,
            actor_role=current_user.role,
            user_id=current_user.id,
            client_ip=client_ip,
            inference_engine=inference_engine,
        )
        results.append(res)

    flagged = sum(1 for r in results if r.risk_score >= 30 or r.is_fraud_predicted)
    return BatchAnalysisResponse(
        total_processed=len(results),
        flagged_count=flagged,
        results=results,
    )


_MAX_CSV_BYTES = 5 * 1024 * 1024
_MAX_CSV_ROWS = 200
_VALID_PAYMENT_METHODS = {
    "credit_card",
    "debit_card",
    "digital_wallet",
    "wire_transfer",
    "crypto_gateway",
}


def _pick_col(row: dict[str, str], *keys: str) -> str:
    for k in keys:
        if k in row and str(row[k]).strip() != "":
            return str(row[k]).strip()
    return ""


@router.post(
    "/upload-csv",
    dependencies=[Depends(enforce_rate_limit)],
)
async def upload_transactions_csv(
    request: Request,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
    inference_engine: FraudInferenceEngine = Depends(get_inference_engine_dep),
) -> dict[str, Any]:
    """Upload a CSV file (max 5 MB / 200 rows), score each valid row, and return a report summary."""
    raw = await file.read(_MAX_CSV_BYTES + 1)
    if len(raw) > _MAX_CSV_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="CSV file exceeds the 5 MB upload limit.",
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file must be UTF-8 encoded text.",
        ) from exc

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file is empty or missing a header row.",
        )

    rows = [
        {str(k).strip().lower(): (str(v).strip() if v is not None else "") for k, v in r.items() if k is not None}
        for r in reader
    ]
    if not rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file contains no data rows.",
        )
    if len(rows) > _MAX_CSV_ROWS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"CSV upload is capped at {_MAX_CSV_ROWS} rows per batch on CPU-only hardware.",
        )

    client_ip = request.client.host if request.client else None
    batch_tag = datetime.now(timezone.utc).strftime("%H%M%S")
    scored_items: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    parsed_entries: list[tuple[int, TransactionAnalyzeRequest]] = []
    seen_csv_tx_ids: set[str] = set()
    _valid_currencies = {"", "USD", "INR", "$", "₹"}

    for idx, r in enumerate(rows, start=1):
        try:
            amt_raw = _pick_col(r, "amount", "transaction_amount", "amt")
            if not amt_raw:
                raise ValueError("Missing required 'amount' column value.")
            cur_raw = _pick_col(r, "currency", "ccy").upper()
            if cur_raw not in _valid_currencies:
                raise ValueError(f"Unsupported currency '{cur_raw}'. Allowed: USD, INR.")
            tx_id = _pick_col(r, "transaction_id", "tx_id", "id") or f"TXN-CSV-{batch_tag}-{idx:03d}"
            if tx_id in seen_csv_tx_ids:
                raise ValueError(f"Duplicate transaction_id '{tx_id}' inside CSV file.")
            seen_csv_tx_ids.add(tx_id)
            cust_id = _pick_col(r, "customer_id", "customer", "cust_id") or f"CUST-CSV-{idx:03d}"
            pm_raw = (_pick_col(r, "payment_method", "method", "payment_rail") or "credit_card").lower()
            if pm_raw not in _VALID_PAYMENT_METHODS:
                raise ValueError(
                    f"Unsupported payment_method '{pm_raw}'. Allowed: {', '.join(sorted(_VALID_PAYMENT_METHODS))}."
                )
            ts_raw = _pick_col(r, "timestamp", "time", "date")
            ts_val = (
                datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                if ts_raw
                else datetime.now(timezone.utc)
            )
            failed_raw = _pick_col(r, "failed_attempts_last_24h", "failed_attempts", "failed")
            req_obj = TransactionAnalyzeRequest(
                transaction_id=tx_id,
                customer_id=cust_id,
                amount=float(amt_raw),
                timestamp=ts_val,
                merchant_id=_pick_col(r, "merchant_id", "merchant") or "MRC-CSV-01",
                merchant_category=_pick_col(r, "merchant_category", "category") or None,
                payment_method=pm_raw,  # type: ignore[arg-type]
                device_info=_pick_col(r, "device_info", "device") or "Unknown Device",
                location=_pick_col(r, "location", "city", "country") or "Unknown Location",
                ip_address=_pick_col(r, "ip_address", "ip") or "198.51.10.22",
                failed_attempts_last_24h=int(failed_raw) if failed_raw else 0,
                is_synthetic_demo=True,
                include_counterfactuals=False,
            )
            parsed_entries.append((idx, req_obj))
        except Exception as exc:
            errors.append({"row": idx, "error": str(exc)})

    parsed_entries.sort(key=lambda item: item[1].timestamp)
    for idx, req_obj in parsed_entries:
        try:
            res = await analyze_and_persist_transaction(
                db=db,
                payload=req_obj,
                actor_email=current_user.email,
                actor_role=current_user.role,
                user_id=current_user.id,
                client_ip=client_ip,
                inference_engine=inference_engine,
            )
            scored_items.append(
                {
                    "row": idx,
                    "transaction_id": res.transaction_id,
                    "customer_id": res.customer_id,
                    "amount": res.amount,
                    "payment_method": res.payment_method,
                    "location": res.location,
                    "prediction_result": res.prediction_result,
                    "fraud_probability": res.fraud_probability,
                    "risk_score": res.risk_score,
                    "risk_category": res.risk_category,
                    "recommended_action": res.recommended_action,
                    "top_reason": res.risk_factors[0] if res.risk_factors else "No major risk signal",
                    "alert_created": res.alert_created,
                }
            )
        except HTTPException as exc:
            errors.append({"row": idx, "transaction_id": req_obj.transaction_id, "error": str(exc.detail)})
        except Exception as exc:
            await db.rollback()
            errors.append({"row": idx, "transaction_id": req_obj.transaction_id, "error": str(exc)})

    high = sum(1 for x in scored_items if x["risk_category"] == "High Risk")
    med = sum(1 for x in scored_items if x["risk_category"] == "Medium Risk")
    low = sum(1 for x in scored_items if x["risk_category"] == "Low Risk")
    return {
        "filename": file.filename or "upload.csv",
        "total_rows": len(rows),
        "processed_count": len(scored_items),
        "error_count": len(errors),
        "summary": {"high_risk": high, "medium_risk": med, "low_risk": low},
        "results": scored_items,
        "errors": errors,
    }


@router.get("", response_model=TransactionListResponse, dependencies=[Depends(enforce_rate_limit)])
async def list_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    customer_id: str | None = Query(default=None),
    risk_category: str | None = Query(default=None),
    is_fraud_predicted: bool | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> TransactionListResponse:
    """List analyzed transactions with optional filtering and pagination."""
    page = await TransactionRepository(db).list_paginated(
        limit=limit,
        offset=offset,
        customer_id=customer_id,
        risk_category=risk_category,
        is_fraud_predicted=is_fraud_predicted,
    )
    total = page.total
    items = [serialize_transaction_summary(row) for row in page.items]

    return TransactionListResponse(total=total, limit=limit, offset=offset, items=items)


@router.get(
    "/{transaction_id}",
    response_model=TransactionAnalysisResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def get_transaction_detail(
    transaction_id: str,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> TransactionAnalysisResponse:
    """Fetch complete transaction, calibrated risk score, SHAP explanation, and behavioural report."""
    row = await TransactionRepository(db).get_by_transaction_id(transaction_id)
    if row is None or row.prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction '{transaction_id}' not found.",
        )

    pred = row.prediction
    first_alert: FraudAlert | None = row.alerts[0] if row.alerts else None
    pred_result, rec_action, _ = derive_decision_labels(
        is_fraud_predicted=pred.is_fraud_predicted,
        risk_score=pred.risk_score,
    )
    tier5 = classify_5tier(int(pred.risk_score), load_risk_policy())
    return TransactionAnalysisResponse(
        transaction_id=row.transaction_id,
        customer_id=row.customer_code,
        amount=row.amount,
        timestamp=row.timestamp,
        merchant_id=row.merchant_id,
        payment_method=row.payment_method,
        device_info=row.device_info,
        location=row.location,
        ip_address=row.ip_address,
        status=row.status,
        is_synthetic_demo=row.is_synthetic_demo,
        fraud_probability=pred.fraud_probability,
        is_probability_calibrated=pred.is_probability_calibrated,
        calibration_method=pred.calibration_method,
        anomaly_score=pred.anomaly_score,
        risk_score=pred.risk_score,
        risk_category=pred.risk_category,
        risk_tier_5=tier5["tier"],
        policy_action=tier5["action"],
        prediction_result=pred_result,
        is_fraud_predicted=pred.is_fraud_predicted,
        decision_threshold=pred.decision_threshold,
        prediction_confidence=pred.prediction_confidence,
        confidence_band=classify_confidence_band(pred.prediction_confidence),
        recommended_action=rec_action,
        model_name=pred.model_name,
        model_version=pred.model_version,
        risk_factors=pred.risk_factors,
        explanation_summary=pred.explanation_summary,
        shap_explanation=pred.shap_explanation,
        behavioural_analysis=pred.behavioural_analysis,
        alert_created=first_alert is not None,
        alert_id=first_alert.id if first_alert else None,
        analyzed_at=pred.created_at,
    )
