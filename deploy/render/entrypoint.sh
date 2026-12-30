#!/bin/sh
set -e

mkdir -p /app/data /app/mlruns /app/reports

if [ -z "${SECRET_KEY:-}" ]; then
  export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
fi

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
        print("[SentinelAI] Seeding 80 simulated demo transactions for fast cold start...")
        await seed_demo_transactions(80)
    else:
        print(f"[SentinelAI] Database ready with {count} transactions.")

asyncio.run(main())
PY

exec uvicorn backend.app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
