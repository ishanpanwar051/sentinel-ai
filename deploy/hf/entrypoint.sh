#!/bin/sh
set -e

mkdir -p /app/data /app/mlruns /app/reports

if [ -z "${SECRET_KEY:-}" ]; then
  export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
  echo "[SentinelAI HF] Generated ephemeral SECRET_KEY for simulation demo."
fi

echo "[SentinelAI HF] Bootstrapping schema, RBAC users, and demo transactions if empty..."
python - <<'PY'
import asyncio
from sqlalchemy import func, select
from backend.app.database.init_db import bootstrap_all
from backend.app.database.session import AsyncSessionLocal
from backend.app.models.entities import Transaction
from scripts.seed_demo_data import seed_demo_transactions

async def main() -> None:
    await bootstrap_all()
    async with AsyncSessionLocal() as db:
        count = (await db.execute(select(func.count()).select_from(Transaction))).scalar_one()
    if count == 0:
        print("[SentinelAI HF] Database empty — seeding 120 simulated demo transactions through real ML engine...")
        await seed_demo_transactions(120)
    else:
        print(f"[SentinelAI HF] Existing database has {count} transactions; skipping seed.")

asyncio.run(main())
PY

echo "[SentinelAI HF] Starting FastAPI on port 7860..."
exec "$@"
