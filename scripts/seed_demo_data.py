"""
Populate SentinelAI database with realistic clearly-labelled synthetic demo transactions
processed end-to-end through the real ML + Behavioural + SHAP inference service.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from backend.app.database.init_db import bootstrap_all
from backend.app.database.redis_client import redis_service
from backend.app.database.session import AsyncSessionLocal
from backend.app.schemas.contracts import TransactionAnalyzeRequest
from backend.app.services.prediction_service import analyze_and_persist_transaction
from ml.data.generator import generate_synthetic_transactions


async def seed_demo_transactions(n_transactions: int = 120) -> None:
    await bootstrap_all()
    await redis_service.connect()

    df = generate_synthetic_transactions(
        n_transactions=n_transactions,
        n_customers=12,
        fraud_rate=0.10,
        seed=99,
        include_noise_and_nulls=False,
    )
    # Shift timestamps close to recent 7 days so dashboard timelines look fresh
    max_ts = df["timestamp"].max()
    now = datetime.now(timezone.utc)
    shift = (now - timedelta(hours=1)) - max_ts
    df["timestamp"] = df["timestamp"] + shift
    df = df.sort_values("timestamp").reset_index(drop=True)

    inserted = 0
    skipped = 0
    async with AsyncSessionLocal() as db:
        for idx, row in df.iterrows():
            tx_id = f"TXN-DEMO-{idx:04d}"
            req = TransactionAnalyzeRequest(
                transaction_id=tx_id,
                customer_id=str(row["customer_id"]),
                amount=float(row["amount"]),
                timestamp=row["timestamp"].to_pydatetime(),
                merchant_id=str(row["merchant_id"]),
                merchant_category=str(row["merchant_category"]),
                payment_method=str(row["payment_method"]),
                device_info=str(row["device_info"]),
                device_type=str(row["device_type"]),
                location=str(row["location"]),
                ip_address=str(row["ip_address"]),
                failed_attempts_last_24h=1 if row["tx_status"] == "failed" else 0,
                tx_status=str(row["tx_status"]),
                is_synthetic_demo=True,
            )
            try:
                await analyze_and_persist_transaction(
                    db=db,
                    payload=req,
                    actor_email="demo-seeder@sentinelai.dev",
                    actor_role="admin",
                )
                inserted += 1
            except Exception:
                await db.rollback()
                skipped += 1

    await redis_service.close()
    print(f"Seeded {inserted} simulated demo transactions through real ML engine ({skipped} skipped).")


if __name__ == "__main__":
    asyncio.run(seed_demo_transactions())
