"""Customer behavioural profiling service backed by PostgreSQL and Redis cache."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.database.redis_client import redis_service
from backend.app.models.entities import Customer, FraudPrediction, Transaction
from ml.features.behavioural import (
    CustomerHistoryState,
    build_state_from_history,
    compute_behavioural_features_for_tx,
    compute_customer_behaviour_profile,
    ensure_utc,
    infer_merchant_category,
)

MAX_HISTORY_ROWS = 500


def _tx_row_to_history_record(row: Transaction) -> dict[str, Any]:
    return {
        "transaction_id": row.transaction_id,
        "timestamp": ensure_utc(row.timestamp),
        "amount": float(row.amount),
        "merchant_id": row.merchant_id,
        "merchant_category": row.merchant_category,
        "payment_method": row.payment_method,
        "device_info": row.device_info,
        "location": row.location,
        "ip_address": row.ip_address,
        "tx_status": row.status,
    }


async def load_customer_history_state(
    db: AsyncSession,
    customer_code: str,
    current_timestamp: datetime,
    inline_previous: list[dict[str, Any]] | None = None,
) -> CustomerHistoryState | None:
    """
    Assemble causal prior customer history strictly BEFORE `current_timestamp`.
    Combines PostgreSQL historical records + Redis short-term state + inline payload history.
    Returns None if zero historical transactions exist (cold start).
    """
    curr_ts = ensure_utc(current_timestamp)
    records: list[dict[str, Any]] = []

    # 1. Load up to 500 recent transactions from PostgreSQL strictly prior to curr_ts
    stmt = (
        select(Transaction)
        .where(
            Transaction.customer_code == customer_code,
            Transaction.timestamp < curr_ts,
        )
        .order_by(desc(Transaction.timestamp))
        .limit(500)
    )
    db_rows = (await db.execute(stmt)).scalars().all()
    seen_keys: set[tuple[str, float]] = set()
    for row in db_rows:
        rec = _tx_row_to_history_record(row)
        seen_keys.add((rec["timestamp"].isoformat(), rec["amount"]))
        records.append(rec)

    # 2. Check Redis transient state for ultra-recent in-flight records
    redis_state = await redis_service.get_json(f"tx:state:{customer_code}") or []
    for item in redis_state:
        ts_raw = item.get("timestamp")
        if not ts_raw:
            continue
        ts = ensure_utc(datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")))
        if ts >= curr_ts:
            continue
        amt = float(item["amount"])
        key = (ts.isoformat(), amt)
        if key not in seen_keys:
            seen_keys.add(key)
            records.append(
                {
                    "timestamp": ts,
                    "amount": amt,
                    "merchant_id": item.get("merchant_id"),
                    "merchant_category": item.get("merchant_category"),
                    "payment_method": item.get("payment_method"),
                    "device_info": item.get("device_info"),
                    "location": item.get("location"),
                    "ip_address": item.get("ip_address"),
                    "tx_status": item.get("tx_status", "completed"),
                }
            )

    # 3. Merge inline previous_transactions supplied in the API call (strictly < curr_ts)
    if inline_previous:
        for item in inline_previous:
            ts = ensure_utc(item["timestamp"])
            if ts >= curr_ts:
                continue
            amt = float(item["amount"])
            key = (ts.isoformat(), amt)
            if key not in seen_keys:
                seen_keys.add(key)
                records.append(
                    {
                        "timestamp": ts,
                        "amount": amt,
                        "merchant_id": item.get("merchant_id"),
                        "merchant_category": item.get("merchant_category"),
                        "payment_method": item.get("payment_method"),
                        "device_info": item.get("device_info"),
                        "location": item.get("location"),
                        "ip_address": item.get("ip_address"),
                        "tx_status": item.get("tx_status", "completed"),
                    }
                )

    if not records:
        return None
    return build_state_from_history(records)


async def upsert_customer_profile_after_tx(
    db: AsyncSession,
    customer_code: str,
    tx_data: dict[str, Any],
) -> Customer:
    """Persist and cache updated customer profile AFTER evaluating the current transaction."""
    stmt = select(Customer).where(Customer.customer_code == customer_code)
    customer = (await db.execute(stmt)).scalar_one_or_none()
    ts = ensure_utc(tx_data["timestamp"])
    amount = float(tx_data["amount"])
    device = str(tx_data.get("device_info") or "").strip()
    location = str(tx_data.get("location") or "").strip()
    m_cat = infer_merchant_category(tx_data.get("merchant_id"), tx_data.get("merchant_category"))
    p_method = str(tx_data.get("payment_method") or "credit_card").strip().lower()

    tx_stmt = (
        select(Transaction)
        .where(Transaction.customer_code == customer_code)
        .order_by(desc(Transaction.timestamp))
        .limit(MAX_HISTORY_ROWS)
    )
    all_txs = list(reversed((await db.execute(tx_stmt)).scalars().all()))
    agg_row = (
        await db.execute(
            select(
                func.count(Transaction.id),
                func.avg(Transaction.amount),
                func.max(Transaction.amount),
            ).where(Transaction.customer_code == customer_code)
        )
    ).one()
    db_total_cnt = int(agg_row[0] or 0)
    db_avg_amt = float(agg_row[1] or 0.0)
    db_max_amt = float(agg_row[2] or 0.0)
    history_records = [_tx_row_to_history_record(t) for t in all_txs]
    has_current = any(t.transaction_id == tx_data["transaction_id"] for t in all_txs)
    if not has_current:
        history_records.append(
            {
                "transaction_id": tx_data["transaction_id"],
                "timestamp": ts,
                "amount": amount,
                "merchant_id": tx_data.get("merchant_id"),
                "merchant_category": m_cat,
                "payment_method": p_method,
                "device_info": device,
                "location": location,
                "ip_address": tx_data.get("ip_address"),
                "tx_status": tx_data.get("tx_status", "completed"),
            }
        )
        eff_total_cnt = db_total_cnt + 1
        eff_avg_amt = ((db_avg_amt * db_total_cnt) + amount) / max(eff_total_cnt, 1)
        eff_max_amt = max(db_max_amt, amount)
    else:
        eff_total_cnt = db_total_cnt
        eff_avg_amt = db_avg_amt
        eff_max_amt = db_max_amt

    profile = compute_customer_behaviour_profile(history_records, customer_id=customer_code)
    state = build_state_from_history(history_records)
    if eff_total_cnt > len(history_records):
        profile["tx_count"] = eff_total_cnt
        profile["avg_amount"] = round(eff_avg_amt, 2)
        profile["max_amount"] = round(eff_max_amt, 2)

    if customer is None:
        home_ctry = location.split(",")[-1].strip().upper() if "," in location else None
        customer = Customer(
            customer_code=customer_code,
            home_country=home_ctry,
            tx_count=int(profile["tx_count"]),
            avg_amount=float(profile["avg_amount"] or 0.0),
            max_amount=float(profile["max_amount"] or 0.0),
            std_amount=float(profile["std_amount"] or 0.0),
            typical_hour_utc=profile["typical_hour_utc"],
            common_devices=list(profile["common_devices"]),
            common_locations=list(profile["common_locations"]),
            common_ip_prefixes=list(profile["common_ip_prefixes"]),
            last_transaction_at=state.last_timestamp or ts,
        )
        db.add(customer)
        await db.flush()
    else:
        customer.tx_count = int(profile["tx_count"])
        customer.avg_amount = float(profile["avg_amount"] or 0.0)
        customer.max_amount = float(profile["max_amount"] or 0.0)
        customer.std_amount = float(profile["std_amount"] or 0.0)
        customer.typical_hour_utc = profile["typical_hour_utc"]
        customer.common_devices = list(profile["common_devices"])[:15]
        customer.common_locations = list(profile["common_locations"])[:15]
        customer.common_ip_prefixes = list(profile["common_ip_prefixes"])[:15]
        if customer.last_transaction_at is None or ts > ensure_utc(customer.last_transaction_at):
            customer.last_transaction_at = ts
        await db.flush()

    cached_profile = {
        **profile,
        "last_transaction_at": customer.last_transaction_at.isoformat()
        if customer.last_transaction_at
        else None,
    }
    await redis_service.set_json(f"customer:profile:{customer_code}", cached_profile, ttl_seconds=600)
    await redis_service.append_tx_state(
        customer_code,
        {
            "transaction_id": tx_data["transaction_id"],
            "timestamp": ts.isoformat(),
            "amount": amount,
            "merchant_id": tx_data.get("merchant_id"),
            "merchant_category": m_cat,
            "payment_method": p_method,
            "device_info": device,
            "location": location,
            "ip_address": tx_data.get("ip_address"),
            "tx_status": tx_data.get("tx_status", "completed"),
        },
    )
    return customer


async def get_customer_behaviour_profile_for_api(
    db: AsyncSession,
    customer_code: str,
    *,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """
    Assemble full customer behavioural profile from historical transactions.
    When `as_of` is provided, restricts strictly to `timestamp < as_of` and bypasses cache.
    Returns explicit insufficient-history status when zero prior transactions exist.
    """
    if as_of is None:
        cached = await redis_service.get_json(f"customer:profile:{customer_code}")
        if (
            isinstance(cached, dict)
            and cached.get("behavioural_analysis_available")
            and "min_amount" in cached
            and "rolling_stats" in cached
            and "risk_trend" in cached
        ):
            last_at_raw = cached.get("last_transaction_at")
            if isinstance(last_at_raw, str):
                cached["last_transaction_at"] = datetime.fromisoformat(last_at_raw)
            return cached

    stmt = select(Transaction).where(Transaction.customer_code == customer_code)
    cnt_stmt = select(func.count(Transaction.id)).where(Transaction.customer_code == customer_code)
    if as_of is not None:
        cutoff = ensure_utc(as_of)
        stmt = stmt.where(Transaction.timestamp < cutoff)
        cnt_stmt = cnt_stmt.where(Transaction.timestamp < cutoff)
    stmt = stmt.order_by(desc(Transaction.timestamp)).limit(MAX_HISTORY_ROWS)

    tx_rows = list(reversed((await db.execute(stmt)).scalars().all()))
    total_cnt = int((await db.execute(cnt_stmt)).scalar_one() or 0)
    history_records = [_tx_row_to_history_record(row) for row in tx_rows]
    profile = compute_customer_behaviour_profile(
        history_records=history_records,
        customer_id=customer_code,
        reference_ts=as_of,
    )
    if total_cnt > len(history_records):
        profile["tx_count"] = total_cnt

    # Attach bounded recent risk trend series for analyst timeline charts
    trend_stmt = (
        select(Transaction.timestamp, FraudPrediction.risk_score, FraudPrediction.fraud_probability, FraudPrediction.risk_category)
        .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
        .where(Transaction.customer_code == customer_code)
    )
    if as_of is not None:
        trend_stmt = trend_stmt.where(Transaction.timestamp < ensure_utc(as_of))
    trend_rows = (await db.execute(trend_stmt.order_by(desc(Transaction.timestamp)).limit(25))).all()
    profile["risk_trend"] = [
        {
            "timestamp": ensure_utc(r[0]).isoformat(),
            "risk_score": int(r[1]),
            "fraud_probability": round(float(r[2]), 5),
            "risk_category": str(r[3]),
        }
        for r in reversed(trend_rows)
    ]

    if as_of is None and profile["behavioural_analysis_available"]:
        serializable = {
            **profile,
            "last_transaction_at": profile["last_transaction_at"].isoformat()
            if profile["last_transaction_at"]
            else None,
        }
        await redis_service.set_json(f"customer:profile:{customer_code}", serializable, ttl_seconds=600)

    return profile


async def evaluate_transaction_behaviour_only(
    db: AsyncSession,
    customer_code: str,
    tx_payload: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate a candidate transaction against strictly prior causal customer history
    without persisting or mutating customer state.
    """
    inline_prev = tx_payload.get("previous_transactions") or []
    history_state = await load_customer_history_state(
        db=db,
        customer_code=customer_code,
        current_timestamp=tx_payload["timestamp"],
        inline_previous=inline_prev,
    )
    _, behavioural_report = compute_behavioural_features_for_tx(
        {"customer_id": customer_code, **tx_payload},
        state=history_state,
    )
    return behavioural_report
