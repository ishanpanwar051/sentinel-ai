"""Advisory Graph-Based Fraud Intelligence routes (NetworkX, bounded, read-only)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_current_user
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.database.session import get_db
from backend.app.models.entities import FraudPrediction, Transaction, User
from ml.graph.service import graph_service

router = APIRouter(prefix="/graph", tags=["Graph Fraud Intelligence"])


async def _load_graph_rows(db: AsyncSession, limit: int = 2000) -> list[dict]:
    """Load only graph-essential columns (skips heavy SHAP/feature JSON blobs to save RAM & latency)."""
    rows = (
        await db.execute(
            select(
                Transaction.transaction_id,
                Transaction.customer_code,
                Transaction.timestamp,
                Transaction.amount,
                Transaction.merchant_id,
                Transaction.payment_method,
                Transaction.device_info,
                Transaction.ip_address,
                FraudPrediction.is_fraud_predicted,
                FraudPrediction.risk_score,
            )
            .outerjoin(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
            .order_by(desc(Transaction.timestamp))
            .limit(limit)
        )
    ).all()
    return [
        {
            "transaction_id": r[0],
            "customer_id": r[1],
            "timestamp": r[2],
            "amount": r[3],
            "merchant_id": r[4],
            "payment_method": r[5],
            "device_info": r[6],
            "ip_address": r[7],
            "is_fraud_predicted": bool(r[8]) if r[8] is not None else False,
            "risk_score": int(r[9]) if r[9] is not None else 0,
        }
        for r in rows
    ]


@router.get("/overview", dependencies=[Depends(enforce_rate_limit)])
async def get_graph_overview(
    top_k: int = Query(default=12, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    """Return shared device/IP hubs, connected components, and advisory risk clusters."""
    txs = await _load_graph_rows(db, limit=2000)
    marker = (len(txs), str(txs[0]["transaction_id"]) if txs else "")
    return await asyncio.to_thread(graph_service.overview, txs, top_k=top_k, marker=marker)


@router.get("/entity/{customer_id}", dependencies=[Depends(enforce_rate_limit)])
async def get_customer_entity_graph(
    customer_id: str,
    exclude_transaction_id: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict:
    """Return depth-2 ego network and advisory relationship indicators for a customer."""
    txs = await _load_graph_rows(db, limit=2000)
    return await asyncio.to_thread(
        graph_service.entity_report,
        txs,
        customer_id=customer_id,
        exclude_transaction_id=exclude_transaction_id,
    )
