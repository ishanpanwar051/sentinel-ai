"""Analytics overview and audit trail endpoints computed strictly from database records."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import case, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_current_user, require_roles
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.core.security import UserRole
from backend.app.database.redis_client import redis_service
from backend.app.database.session import get_db
from backend.app.models.entities import AuditLog, FraudAlert, FraudPrediction, Transaction, User
from backend.app.schemas.contracts import OverviewAnalyticsResponse, RiskPolicyUpdateRequest

router = APIRouter(prefix="/analytics", tags=["Analytics & Audit Logs"])


@router.get("/overview", response_model=OverviewAnalyticsResponse, dependencies=[Depends(enforce_rate_limit)])
async def get_analytics_overview(
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> OverviewAnalyticsResponse:
    """Return real aggregated transaction, risk, and alert metrics from PostgreSQL (cached in Redis)."""
    cached = await redis_service.get_json("analytics:overview")
    if cached is not None:
        return OverviewAnalyticsResponse(**cached)

    # SQL-side KPI aggregation (bounded memory even on millions of rows)
    kpi_row = (
        await db.execute(
            select(
                func.count(Transaction.id),
                func.coalesce(func.sum(case((FraudPrediction.is_fraud_predicted.is_(True), 1), else_=0)), 0),
                func.coalesce(func.sum(case((FraudPrediction.is_fraud_predicted.is_(False), 1), else_=0)), 0),
                func.coalesce(func.sum(case((FraudPrediction.is_fraud_predicted.is_(True), Transaction.amount), else_=0.0)), 0.0),
                func.coalesce(func.sum(case((FraudPrediction.is_fraud_predicted.is_(False), Transaction.amount), else_=0.0)), 0.0),
                func.coalesce(func.avg(FraudPrediction.risk_score), 0.0),
            )
            .select_from(Transaction)
            .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
        )
    ).one()

    total_tx = int(kpi_row[0] or 0)
    if total_tx == 0:
        empty_payload = OverviewAnalyticsResponse(
            total_transactions=0,
            fraudulent_transactions=0,
            genuine_transactions=0,
            fraud_amount=0.0,
            genuine_amount=0.0,
            fraud_detection_rate=0.0,
            average_risk_score=0.0,
            open_alerts_count=0,
            simulated_blocked_count=0,
            risk_distribution={"Low Risk": 0, "Medium Risk": 0, "High Risk": 0},
            fraud_trends=[],
            payment_method_breakdown=[],
            data_is_empty=True,
        )
        await redis_service.set_json("analytics:overview", empty_payload.model_dump(), ttl_seconds=15)
        return empty_payload

    fraud_tx = int(kpi_row[1] or 0)
    genuine_tx = int(kpi_row[2] or 0)
    fraud_amt = float(kpi_row[3] or 0.0)
    genuine_amt = float(kpi_row[4] or 0.0)
    avg_risk = float(kpi_row[5] or 0.0)

    dist_rows = (
        await db.execute(
            select(FraudPrediction.risk_category, func.count(FraudPrediction.id)).group_by(
                FraudPrediction.risk_category
            )
        )
    ).all()
    risk_dist = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    for cat, cnt in dist_rows:
        risk_dist[str(cat)] = int(cnt)

    # SQL-side payment-method breakdown
    pm_rows = (
        await db.execute(
            select(
                Transaction.payment_method,
                func.count(Transaction.id),
                func.coalesce(func.sum(case((FraudPrediction.is_fraud_predicted.is_(True), 1), else_=0)), 0),
                func.coalesce(func.sum(Transaction.amount), 0.0),
            )
            .select_from(Transaction)
            .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
            .group_by(Transaction.payment_method)
            .order_by(Transaction.payment_method)
        )
    ).all()
    pm_breakdown = [
        {
            "payment_method": str(pm),
            "total_count": int(cnt),
            "flagged_count": int(f_cnt),
            "flagged_rate": round(int(f_cnt) / max(int(cnt), 1), 4),
            "total_amount": round(float(amt), 2),
        }
        for pm, cnt, f_cnt, amt in pm_rows
    ]

    # SQL-side alert counts
    alert_counts_rows = (
        await db.execute(select(FraudAlert.status, func.count(FraudAlert.id)).group_by(FraudAlert.status))
    ).all()
    alert_counts = {str(st): int(cnt) for st, cnt in alert_counts_rows}
    open_alerts = alert_counts.get("open", 0)
    sim_blocked = alert_counts.get("simulated_blocked", 0)

    # Dialect-safe daily trends computed over bounded recent rows (timestamp, amount, risk, flag)
    from collections import defaultdict

    trend_rows = (
        await db.execute(
            select(
                Transaction.timestamp,
                Transaction.amount,
                FraudPrediction.risk_score,
                FraudPrediction.is_fraud_predicted,
                FraudPrediction.fraud_probability,
            )
            .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
            .order_by(desc(Transaction.timestamp))
            .limit(5000)
        )
    ).all()
    daily_buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"date": "", "total": 0, "fraud": 0, "total_amount": 0.0, "risk_sum": 0.0, "prob_sum": 0.0}
    )
    for ts, amt, r_score, is_flagged, f_prob in reversed(trend_rows):
        day_key = ts.strftime("%Y-%m-%d")
        d = daily_buckets[day_key]
        d["date"] = day_key
        d["total"] += 1
        d["fraud"] += 1 if bool(is_flagged) else 0
        d["total_amount"] += float(amt)
        d["risk_sum"] += float(r_score)
        d["prob_sum"] += float(f_prob)

    trends = [
        {
            "date": k,
            "total_transactions": v["total"],
            "flagged_transactions": v["fraud"],
            "total_amount": round(v["total_amount"], 2),
            "avg_risk_score": round(v["risk_sum"] / max(v["total"], 1), 2),
            "avg_fraud_probability": round(v["prob_sum"] / max(v["total"], 1), 5),
        }
        for k, v in sorted(daily_buckets.items())
    ]

    resp = OverviewAnalyticsResponse(
        total_transactions=total_tx,
        fraudulent_transactions=fraud_tx,
        genuine_transactions=genuine_tx,
        fraud_amount=round(fraud_amt, 2),
        genuine_amount=round(genuine_amt, 2),
        fraud_detection_rate=round(fraud_tx / max(total_tx, 1), 5),
        average_risk_score=round(avg_risk, 2),
        open_alerts_count=open_alerts,
        simulated_blocked_count=sim_blocked,
        risk_distribution=risk_dist,
        fraud_trends=trends,
        payment_method_breakdown=pm_breakdown,
        data_is_empty=False,
    )
    await redis_service.set_json("analytics:overview", resp.model_dump(), ttl_seconds=20)
    return resp


@router.get("/breakdown", dependencies=[Depends(enforce_rate_limit)])
async def get_fraud_analytics_breakdown(
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Return real DB-computed fraud breakdowns by location, payment rail, device, amount, month & FP stats."""
    from collections import defaultdict

    rows = (
        await db.execute(
            select(
                Transaction.timestamp,
                Transaction.amount,
                Transaction.location,
                Transaction.payment_method,
                Transaction.device_type,
                Transaction.customer_code,
                FraudPrediction.risk_score,
                FraudPrediction.is_fraud_predicted,
                Transaction.actual_is_fraud,
            )
            .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
            .order_by(desc(Transaction.timestamp))
            .limit(5000)
        )
    ).all()

    by_location: dict[str, dict[str, Any]] = defaultdict(lambda: {"name": "", "total": 0, "fraud": 0, "amount": 0.0})
    by_device: dict[str, dict[str, Any]] = defaultdict(lambda: {"name": "", "total": 0, "fraud": 0, "amount": 0.0})
    by_method: dict[str, dict[str, Any]] = defaultdict(lambda: {"name": "", "total": 0, "fraud": 0, "amount": 0.0})
    by_month: dict[str, dict[str, Any]] = defaultdict(lambda: {"period": "", "total": 0, "fraud": 0, "amount": 0.0})
    by_customer: dict[str, dict[str, Any]] = defaultdict(lambda: {"customer_id": "", "total": 0, "fraud": 0, "risk_sum": 0.0, "amount": 0.0})
    amount_buckets: dict[str, dict[str, Any]] = {
        "$0–100": {"bucket": "$0–100", "total": 0, "fraud": 0},
        "$100–500": {"bucket": "$100–500", "total": 0, "fraud": 0},
        "$500–2,000": {"bucket": "$500–2,000", "total": 0, "fraud": 0},
        "$2,000+": {"bucket": "$2,000+", "total": 0, "fraud": 0},
    }

    fp = tp = tn = fn = labeled_count = 0
    for ts, amt, loc, pm, dev, cust, r_score, is_pred, actual in rows:
        amt_f = float(amt)
        flagged = bool(is_pred)
        loc_k = str(loc or "Unknown")
        dev_k = str(dev or "unknown")
        pm_k = str(pm or "unknown")
        mo_k = ts.strftime("%Y-%m")

        for store, key in ((by_location, loc_k), (by_device, dev_k), (by_method, pm_k)):
            d = store[key]
            d["name"] = key
            d["total"] += 1
            d["fraud"] += 1 if flagged else 0
            d["amount"] += amt_f

        md = by_month[mo_k]
        md["period"] = mo_k
        md["total"] += 1
        md["fraud"] += 1 if flagged else 0
        md["amount"] += amt_f

        cd = by_customer[str(cust)]
        cd["customer_id"] = str(cust)
        cd["total"] += 1
        cd["fraud"] += 1 if flagged else 0
        cd["risk_sum"] += float(r_score)
        cd["amount"] += amt_f

        bk = "$0–100" if amt_f < 100 else ("$100–500" if amt_f < 500 else ("$500–2,000" if amt_f < 2000 else "$2,000+"))
        amount_buckets[bk]["total"] += 1
        amount_buckets[bk]["fraud"] += 1 if flagged else 0

        if actual is not None:
            labeled_count += 1
            act_b = bool(actual)
            if flagged and act_b:
                tp += 1
            elif flagged and not act_b:
                fp += 1
            elif not flagged and act_b:
                fn += 1
            else:
                tn += 1

    def _finish_cat(d: dict[str, dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
        out = [
            {
                "name": v["name"],
                "total": v["total"],
                "fraud": v["fraud"],
                "fraud_rate_pct": round(v["fraud"] / max(v["total"], 1) * 100.0, 1),
                "amount": round(v["amount"], 2),
            }
            for v in d.values()
        ]
        out.sort(key=lambda x: (x["fraud"], x["total"]), reverse=True)
        return out[:limit]

    high_risk_customers = sorted(
        [
            {
                "customer_id": v["customer_id"],
                "transactions": v["total"],
                "flagged": v["fraud"],
                "avg_risk_score": round(v["risk_sum"] / max(v["total"], 1), 1),
                "total_amount": round(v["amount"], 2),
            }
            for v in by_customer.values()
        ],
        key=lambda x: (x["avg_risk_score"], x["flagged"]),
        reverse=True,
    )[:10]

    monthly = [
        {
            "period": v["period"],
            "total": v["total"],
            "fraud": v["fraud"],
            "amount": round(v["amount"], 2),
        }
        for v in sorted(by_month.values(), key=lambda x: x["period"])
    ]

    return {
        "rows_analyzed": len(rows),
        "by_location": _finish_cat(by_location),
        "by_payment_method": _finish_cat(by_method),
        "by_device": _finish_cat(by_device),
        "by_amount_bucket": list(amount_buckets.values()),
        "monthly_trends": monthly,
        "high_risk_customers": high_risk_customers,
        "false_positive_analysis": {
            "status": "AVAILABLE" if labeled_count > 0 else "AWAITING_LABELS",
            "labeled_count": labeled_count,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "false_positive_rate_pct": round(fp / max(fp + tn, 1) * 100.0, 2) if (fp + tn) > 0 else None,
        },
    }


@router.get("/settings/policy", dependencies=[Depends(enforce_rate_limit)])
async def get_risk_policy_settings(
    _: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Return active configurable 5-tier risk policy and display settings."""
    from backend.app.core.policy import load_risk_policy

    return load_risk_policy()


@router.put("/settings/policy", dependencies=[Depends(enforce_rate_limit)])
async def update_risk_policy_settings(
    payload: RiskPolicyUpdateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> dict[str, Any]:
    """Update configurable 5-tier risk thresholds (Admin only; audited with before/after diff)."""
    from fastapi import HTTPException, status

    from backend.app.core.policy import load_risk_policy, save_risk_policy
    from backend.app.services.audit_service import record_audit_log

    previous_policy = load_risk_policy()
    try:
        saved = save_risk_policy(payload.model_dump())
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    await record_audit_log(
        db,
        actor_email=current_user.email,
        actor_role=current_user.role,
        user_id=current_user.id,
        action="RISK_POLICY_UPDATED",
        resource_type="risk_policy",
        resource_id="default",
        details={"previous_policy": previous_policy, "new_policy": saved},
        ip_address=request.client.host if request.client else None,
    )
    await db.commit()
    return saved


@router.get("/stream/status", dependencies=[Depends(enforce_rate_limit)])
async def get_auto_stream_status(
    _: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Return live status of the simulated background Auto-Pilot transaction feed."""
    from backend.app.services.auto_stream import auto_stream_service

    return auto_stream_service.status()


@router.post("/stream/toggle", dependencies=[Depends(enforce_rate_limit)])
async def toggle_auto_stream(
    paused: bool = Query(..., description="Set true to pause, false to resume demo Auto-Pilot stream."),
    _: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
) -> dict[str, Any]:
    """Pause or resume the simulated background Auto-Pilot transaction stream."""
    from backend.app.services.auto_stream import auto_stream_service

    return auto_stream_service.set_paused(paused)


@router.get("/audit-logs", dependencies=[Depends(enforce_rate_limit)])
async def get_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
) -> dict[str, Any]:
    """Return recent security and alert review audit trail entries."""
    rows = (
        (await db.execute(select(AuditLog).order_by(desc(AuditLog.created_at)).limit(limit)))
        .scalars()
        .all()
    )
    return {
        "total": len(rows),
        "items": [
            {
                "id": r.id,
                "actor_email": r.actor_email,
                "actor_role": r.actor_role,
                "action": r.action,
                "resource_type": r.resource_type,
                "resource_id": r.resource_id,
                "details": r.details,
                "ip_address": r.ip_address,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }
