"""Customer behavioural profiling and real-time behavioural risk evaluation endpoints."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.api.deps import get_current_user
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.database.session import get_db
from backend.app.models.entities import Customer, Transaction, User
from backend.app.schemas.contracts import (
    BehaviouralAnalysisResponse,
    BehaviouralEvaluationRequest,
    CustomerBehaviourResponse,
)
from backend.app.services.behavioural_service import (
    evaluate_transaction_behaviour_only,
    get_customer_behaviour_profile_for_api,
)
from backend.app.services.prediction_service import serialize_transaction_summary
from ml.features.behavioural import ensure_utc

router = APIRouter(prefix="/customers", tags=["Customer Behaviour Analysis"])


@router.get("", dependencies=[Depends(enforce_rate_limit)])
async def list_customers(
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    """List profiled customers ordered by historical transaction volume."""
    total_count = int((await db.execute(select(func.count(Customer.id)))).scalar_one() or 0)
    rows = (
        (await db.execute(select(Customer).order_by(desc(Customer.tx_count)).limit(limit)))
        .scalars()
        .all()
    )
    return {
        "total": total_count,
        "items": [
            {
                "customer_id": c.customer_code,
                "home_country": c.home_country,
                "tx_count": c.tx_count,
                "avg_amount": c.avg_amount,
                "max_amount": c.max_amount,
                "typical_hour_utc": c.typical_hour_utc,
                "common_devices": c.common_devices,
                "common_locations": c.common_locations,
                "last_transaction_at": c.last_transaction_at.isoformat()
                if c.last_transaction_at
                else None,
            }
            for c in rows
        ],
    }


@router.get(
    "/{customer_id}/behavior",
    response_model=CustomerBehaviourResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def get_customer_behavior(
    customer_id: str,
    as_of: datetime | None = Query(
        default=None,
        description="Optional causal cutoff timestamp; returns profile strictly prior to `as_of`.",
    ),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> CustomerBehaviourResponse:
    """
    Retrieve real historical behavioural profile (rolling stats, spending patterns, min/avg/max,
    frequency, common devices/locations/hours). Explicitly returns insufficient-history status
    when no prior historical transactions exist.
    """
    profile = await get_customer_behaviour_profile_for_api(db, customer_id, as_of=as_of)

    if not profile["behavioural_analysis_available"]:
        return CustomerBehaviourResponse(
            customer_id=customer_id,
            behavioural_analysis_available=False,
            history_status="INSUFFICIENT_HISTORY",
            insufficient_history=True,
            baseline_reliable=False,
            message=profile["message"],
            tx_count=0,
            avg_amount=None,
            max_amount=None,
            min_amount=None,
            std_amount=None,
            tx_frequency_per_day=None,
            tx_frequency_per_week=None,
            typical_hour_utc=None,
            typical_hours_utc=[],
            common_devices=[],
            common_locations=[],
            common_ip_prefixes=[],
            rolling_stats={},
            spending_patterns={},
            last_transaction_at=None,
            recent_transactions=[],
        )

    tx_stmt = (
        select(Transaction)
        .options(selectinload(Transaction.prediction))
        .where(Transaction.customer_code == customer_id)
    )
    if as_of is not None:
        tx_stmt = tx_stmt.where(Transaction.timestamp < ensure_utc(as_of))
    tx_rows = (
        (await db.execute(tx_stmt.order_by(desc(Transaction.timestamp)).limit(50)))
        .scalars()
        .all()
    )

    recent_txs = [serialize_transaction_summary(t) for t in tx_rows]

    return CustomerBehaviourResponse(
        customer_id=customer_id,
        behavioural_analysis_available=True,
        history_status=profile["history_status"],
        insufficient_history=False,
        baseline_reliable=bool(profile["baseline_reliable"]),
        message=profile["message"],
        tx_count=int(profile["tx_count"]),
        avg_amount=profile["avg_amount"],
        max_amount=profile["max_amount"],
        min_amount=profile["min_amount"],
        std_amount=profile["std_amount"],
        tx_frequency_per_day=profile["tx_frequency_per_day"],
        tx_frequency_per_week=profile["tx_frequency_per_week"],
        typical_hour_utc=profile["typical_hour_utc"],
        typical_hours_utc=profile["typical_hours_utc"],
        common_devices=profile["common_devices"],
        common_locations=profile["common_locations"],
        common_ip_prefixes=profile["common_ip_prefixes"],
        rolling_stats=profile["rolling_stats"],
        spending_patterns=profile["spending_patterns"],
        risk_trend=profile.get("risk_trend", []),
        last_transaction_at=profile["last_transaction_at"],
        recent_transactions=recent_txs,
    )


@router.post(
    "/{customer_id}/behavior/evaluate",
    response_model=BehaviouralAnalysisResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def evaluate_customer_transaction_behavior(
    customer_id: str,
    payload: BehaviouralEvaluationRequest,
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> BehaviouralAnalysisResponse:
    """
    Evaluate a candidate transaction against strictly causal prior history (< payload.timestamp)
    without persisting or mutating customer history.
    """
    report = await evaluate_transaction_behaviour_only(
        db=db,
        customer_code=customer_id,
        tx_payload=payload.model_dump(),
    )
    return BehaviouralAnalysisResponse(**report)
