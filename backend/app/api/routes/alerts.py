"""Fraud alert queue and human-in-the-loop simulated blocking approval routes."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_current_user, require_roles
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.core.security import UserRole
from backend.app.database.redis_client import redis_service
from backend.app.database.repositories import FraudAlertRepository
from backend.app.database.session import get_db
from backend.app.models.entities import Transaction, User
from backend.app.schemas.contracts import (
    AlertDecisionRequest,
    AlertDecisionResponse,
    FraudAlertItem,
    FraudAlertListResponse,
)
from backend.app.services.audit_service import record_audit_log

router = APIRouter(prefix="/fraud", tags=["Fraud Alerts & Human Approval"])


@router.get("/alerts", response_model=FraudAlertListResponse, dependencies=[Depends(enforce_rate_limit)])
async def list_fraud_alerts(
    alert_status: str | None = Query(default=None, alias="status"),
    risk_category: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> FraudAlertListResponse:
    """List fraud alerts ordered by creation time descending with server-side pagination."""
    page = await FraudAlertRepository(db).list_paginated(
        status=alert_status, risk_category=risk_category, limit=limit, offset=offset
    )
    rows = page.items
    items = [
        FraudAlertItem(
            id=alert.id,
            transaction_id=alert.transaction_id,
            customer_id=alert.customer_code,
            amount=tx.amount,
            merchant_id=tx.merchant_id,
            location=tx.location,
            risk_score=alert.risk_score,
            risk_category=alert.risk_category,
            fraud_probability=pred.fraud_probability,
            status=alert.status,
            requires_human_approval=alert.requires_human_approval,
            risk_factors=pred.risk_factors,
            explanation_summary=pred.explanation_summary,
            review_notes=alert.review_notes,
            reviewed_at=alert.reviewed_at,
            created_at=alert.created_at,
        )
        for alert, tx, pred in rows
    ]
    return FraudAlertListResponse(total=page.total, items=items)


@router.post(
    "/alerts/{alert_id}/decision",
    response_model=AlertDecisionResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def decide_fraud_alert(
    alert_id: int,
    payload: AlertDecisionRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
) -> AlertDecisionResponse:
    """
    Human-in-the-loop review for flagged transactions.
    Simulated transaction blocking requires explicit `confirm_human_approval=true`.
    """
    repo = FraudAlertRepository(db)
    alert = await repo.get_by_id(alert_id)
    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Fraud alert {alert_id} not found.",
        )

    if payload.decision == "simulated_blocked" and not payload.confirm_human_approval:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Simulated transaction blocking requires explicit human approval (`confirm_human_approval=true`).",
        )

    prev_status = alert.status
    allowed_transitions: dict[str, set[str]] = {
        "open": {"approved_genuine", "simulated_blocked", "escalated", "dismissed"},
        "escalated": {"approved_genuine", "simulated_blocked", "dismissed"},
        "approved_genuine": {"escalated", "simulated_blocked"} if current_user.role == UserRole.ADMIN.value else set(),
        "dismissed": {"escalated"} if current_user.role == UserRole.ADMIN.value else set(),
        "simulated_blocked": {"approved_genuine", "escalated"} if current_user.role == UserRole.ADMIN.value else set(),
    }
    if payload.decision != prev_status and payload.decision not in allowed_transitions.get(prev_status, set()):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Invalid alert status transition '{prev_status}' -> '{payload.decision}' "
                f"for role '{current_user.role}'. Admin role required to override finalized dispositions."
            ),
        )

    await repo.update_decision(
        alert,
        new_status=payload.decision,
        reviewer_user_id=current_user.id,
        notes=payload.notes,
    )
    now = alert.reviewed_at or datetime.now(timezone.utc)

    tx = (
        await db.execute(select(Transaction).where(Transaction.id == alert.transaction_pk))
    ).scalar_one_or_none()
    if tx is not None:
        if payload.decision == "simulated_blocked":
            tx.status = "simulated_blocked"
        elif payload.decision == "approved_genuine":
            tx.status = "approved_genuine"

    sim_note = (
        "SIMULATION ONLY: Transaction marked as simulated_blocked following explicit human approval. No live banking network action was executed."
        if payload.decision == "simulated_blocked"
        else f"Alert disposition updated to '{payload.decision}' by human reviewer."
    )

    await record_audit_log(
        db,
        actor_email=current_user.email,
        actor_role=current_user.role,
        user_id=current_user.id,
        action="ALERT_REVIEW_DECISION",
        resource_type="fraud_alert",
        resource_id=str(alert.id),
        details={
            "transaction_id": alert.transaction_id,
            "previous_status": prev_status,
            "new_status": payload.decision,
            "confirm_human_approval": payload.confirm_human_approval,
            "notes": payload.notes,
        },
        ip_address=request.client.host if request.client else None,
    )
    await db.commit()
    await redis_service.delete("analytics:overview")

    return AlertDecisionResponse(
        alert_id=alert.id,
        transaction_id=alert.transaction_id,
        previous_status=prev_status,
        new_status=payload.decision,
        simulated_action_note=sim_note,
        reviewed_by=current_user.email,
        reviewed_at=now,
    )
