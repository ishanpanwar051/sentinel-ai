"""
Database-connected conversational Fraud Investigation Assistant.

Answers natural-language analyst queries strictly from persisted SQL records:
- "Why was TXN-XXX flagged?"
- "Show similar suspicious transactions"
- "Which customers have the highest risk?"
- "Summarize open / high-risk alerts"

Never invents records, never calls external paid LLM APIs, and never auto-blocks.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.database.repositories import TransactionRepository
from backend.app.models.entities import FraudAlert, FraudPrediction, Transaction
from backend.app.services.assistant_service import run_investigation_assistant

_TX_ID_RE = re.compile(r"\b([A-Za-z]{2,6}-[A-Za-z0-9_\-]{3,56})\b")


def _extract_tx_ids(message: str) -> list[str]:
    found: list[str] = []
    for match in _TX_ID_RE.findall(message):
        up = match.upper()
        if up.startswith(("TX-", "TXN-", "QA-", "BENCH-", "TEST-")) and match not in found:
            found.append(match)
    return found


def _extract_tx_id(message: str) -> str | None:
    ids = _extract_tx_ids(message)
    return ids[0] if ids else None


async def answer_assistant_query(
    db: AsyncSession,
    *,
    message: str,
    actor_email: str,
    actor_role: str,
    user_id: int | None = None,
    client_ip: str | None = None,
) -> dict[str, Any]:
    text = (message or "").strip()
    low = text.lower()
    now_iso = datetime.now(timezone.utc).isoformat()
    tx_ids = _extract_tx_ids(text)
    tx_id = tx_ids[0] if tx_ids else None

    # 0. Compare two transactions
    if "compare" in low:
        if len(tx_ids) >= 2:
            repo = TransactionRepository(db)
            t1 = await repo.get_by_transaction_id(tx_ids[0])
            t2 = await repo.get_by_transaction_id(tx_ids[1])
            missing = [tid for tid, obj in ((tx_ids[0], t1), (tx_ids[1], t2)) if obj is None]
            if missing:
                return {
                    "reply": f"Could not find transaction(s) in the database: {', '.join(missing)}. Check the IDs and try again.",
                    "intent": "compare_transactions",
                    "citations": ["transactions"],
                    "matches": [],
                    "auto_block_executed": False,
                    "generated_at": now_iso,
                }
            assert t1 is not None and t2 is not None
            p1, p2 = t1.prediction, t2.prediction
            reply = (
                f"Comparison between {t1.transaction_id} and {t2.transaction_id}:\n"
                f"- Amount: {t1.amount:.2f} vs {t2.amount:.2f}\n"
                f"- Location: {t1.location or 'Unknown'} vs {t2.location or 'Unknown'}\n"
                f"- Payment: {t1.payment_method} vs {t2.payment_method}\n"
                f"- Device: {t1.device_info or 'Unknown'} vs {t2.device_info or 'Unknown'}\n"
                f"- Risk Score: {p1.risk_score if p1 else 'N/A'}/100 vs {p2.risk_score if p2 else 'N/A'}/100\n"
                f"- Fraud Prob: {f'{p1.fraud_probability:.1%}' if p1 else 'N/A'} vs {f'{p2.fraud_probability:.1%}' if p2 else 'N/A'}"
            )
            return {
                "reply": reply,
                "intent": "compare_transactions",
                "citations": ["transactions", "fraud_predictions"],
                "matches": [
                    {"transaction_id": t.transaction_id, "customer_id": t.customer_code, "amount": round(float(t.amount), 2), "location": t.location, "risk_score": int(p.risk_score) if p else 0}
                    for t, p in ((t1, p1), (t2, p2))
                ],
                "auto_block_executed": False,
                "generated_at": now_iso,
            }
        return {
            "reply": "To compare two payments, include two real transaction IDs (e.g., \"Compare TXN-AUTO-... and TXN-AUTO-...\").",
            "intent": "compare_transactions",
            "citations": ["transactions"],
            "matches": [],
            "auto_block_executed": False,
            "generated_at": now_iso,
        }

    # 1. Similar suspicious transactions lookup
    if "similar" in low:
        anchor = None
        if tx_id:
            anchor = await TransactionRepository(db).get_by_transaction_id(tx_id)
        if anchor is None:
            latest_row = (
                await db.execute(
                    select(Transaction, FraudPrediction)
                    .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
                    .where(FraudPrediction.risk_score >= 60)
                    .order_by(desc(Transaction.timestamp))
                    .limit(1)
                )
            ).first()
            if latest_row:
                anchor = latest_row[0]

        if anchor is None:
            return {
                "reply": "No high-risk transactions are stored yet to match similar patterns against.",
                "intent": "similar_transactions",
                "citations": ["transactions", "fraud_predictions"],
                "matches": [],
                "auto_block_executed": False,
                "generated_at": now_iso,
            }

        cand_rows = (
            await db.execute(
                select(Transaction, FraudPrediction)
                .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
                .where(Transaction.transaction_id != anchor.transaction_id)
                .where(FraudPrediction.risk_score >= 30)
                .order_by(desc(Transaction.timestamp))
                .limit(200)
            )
        ).all()

        matches: list[dict[str, Any]] = []
        for t, p in cand_rows:
            reasons: list[str] = []
            score = 0
            if t.payment_method == anchor.payment_method:
                score += 2
                reasons.append(f"same payment method ({t.payment_method})")
            if anchor.location and t.location == anchor.location:
                score += 2
                reasons.append(f"same location ({t.location})")
            if anchor.device_info and t.device_info == anchor.device_info:
                score += 3
                reasons.append("same device")
            if anchor.merchant_category and t.merchant_category == anchor.merchant_category:
                score += 1
                reasons.append(f"same category ({t.merchant_category})")
            if score >= 2:
                matches.append(
                    {
                        "transaction_id": t.transaction_id,
                        "customer_id": t.customer_code,
                        "amount": round(float(t.amount), 2),
                        "risk_score": int(p.risk_score),
                        "risk_category": str(p.risk_category),
                        "location": t.location,
                        "similarity_score": score,
                        "matched_on": reasons,
                    }
                )
        matches.sort(key=lambda m: (m["similarity_score"], m["risk_score"]), reverse=True)
        top_matches = matches[:10]
        reply = (
            f"Found **{len(top_matches)}** suspicious transaction(s) in the database sharing patterns with "
            f"`{anchor.transaction_id}` ({anchor.payment_method}, {anchor.location or 'unknown location'})."
            if top_matches
            else f"No other suspicious transactions currently share device, location, or payment patterns with `{anchor.transaction_id}`."
        )
        return {
            "reply": reply,
            "intent": "similar_transactions",
            "anchor_transaction_id": anchor.transaction_id,
            "citations": ["transactions", "fraud_predictions"],
            "matches": top_matches,
            "auto_block_executed": False,
            "generated_at": now_iso,
        }

    # 2. Specific transaction explanation ("Why was TXN-... flagged?")
    if tx_id or any(k in low for k in ("why was", "explain", "latest high", "latest flag", "last fraud")):
        target_id = tx_id
        if not target_id:
            row = (
                await db.execute(
                    select(Transaction.transaction_id)
                    .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
                    .order_by(desc(FraudPrediction.risk_score), desc(Transaction.timestamp))
                    .limit(1)
                )
            ).first()
            target_id = row[0] if row else None

        if not target_id:
            return {
                "reply": "No analyzed transactions exist in the database yet.",
                "intent": "explain_transaction",
                "citations": ["transactions"],
                "matches": [],
                "auto_block_executed": False,
                "generated_at": now_iso,
            }

        brief = await run_investigation_assistant(
            db,
            transaction_id=target_id,
            actor_email=actor_email,
            actor_role=actor_role,
            user_id=user_id,
            client_ip=client_ip,
        )
        return {
            "reply": brief["summary_markdown"],
            "intent": "explain_transaction",
            "anchor_transaction_id": target_id,
            "citations": ["transactions", "fraud_predictions", "customer_behaviour_prior", "entity_graph"],
            "matched_policies": brief.get("matched_policies", []),
            "matches": [],
            "auto_block_executed": False,
            "generated_at": now_iso,
        }

    # 3. Highest-risk customers lookup
    if "customer" in low or "account" in low or "user" in low:
        rows = (
            await db.execute(
                select(
                    Transaction.customer_code,
                    func.count(Transaction.id),
                    func.avg(FraudPrediction.risk_score),
                    func.max(FraudPrediction.risk_score),
                    func.sum(Transaction.amount),
                )
                .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
                .group_by(Transaction.customer_code)
                .order_by(desc(func.max(FraudPrediction.risk_score)), desc(func.avg(FraudPrediction.risk_score)))
                .limit(8)
            )
        ).all()
        cust_matches = [
            {
                "customer_id": str(c),
                "tx_count": int(cnt),
                "avg_risk_score": round(float(avg_r or 0.0), 1),
                "max_risk_score": int(max_r or 0),
                "total_amount": round(float(amt or 0.0), 2),
            }
            for c, cnt, avg_r, max_r, amt in rows
        ]
        reply = (
            f"Here are the top **{len(cust_matches)}** customers ranked by peak and average risk score from the database."
            if cust_matches
            else "No customer transaction history is stored yet."
        )
        return {
            "reply": reply,
            "intent": "high_risk_customers",
            "citations": ["transactions", "fraud_predictions"],
            "matches": cust_matches,
            "auto_block_executed": False,
            "generated_at": now_iso,
        }

    # 3b. Today's activity summary (strict UTC day window)
    if "today" in low:
        today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        today_rows = (
            await db.execute(
                select(Transaction, FraudPrediction)
                .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
                .where(Transaction.created_at >= today_start)
                .order_by(desc(FraudPrediction.risk_score), desc(Transaction.created_at))
            )
        ).all()
        tot_today = len(today_rows)
        flagged_today = sum(1 for _, p in today_rows if p.is_fraud_predicted or p.risk_score >= 30)
        high_today = sum(1 for _, p in today_rows if p.risk_score >= 70)
        amt_today = sum(float(t.amount) for t, p in today_rows if p.is_fraud_predicted or p.risk_score >= 70)
        return {
            "reply": (
                f"Today's activity (UTC): **{tot_today}** payments analyzed, **{flagged_today}** flagged "
                f"(**{high_today}** High/Critical risk), with **{amt_today:,.2f}** in flagged volume."
            ),
            "intent": "today_summary",
            "citations": ["transactions", "fraud_predictions"],
            "matches": [
                {
                    "transaction_id": t.transaction_id,
                    "customer_id": t.customer_code,
                    "amount": round(float(t.amount), 2),
                    "risk_score": int(p.risk_score),
                    "risk_category": str(p.risk_category),
                    "location": t.location,
                }
                for t, p in today_rows[:5]
                if p.risk_score >= 30
            ],
            "auto_block_executed": False,
            "generated_at": now_iso,
        }

    # 4. Known summary/alert intents vs unrecognized input
    is_summary_intent = any(
        k in low
        for k in ("alert", "summary", "summarize", "status", "open", "overview", "fraud", "suspicious", "pending", "hi", "hello", "help")
    )
    if not is_summary_intent:
        return {
            "reply": (
                "I couldn't match that question to a supported database query. Try one of these:\n"
                "- \"Summarize open alerts and current status\"\n"
                "- \"Summarize today's fraud activity\"\n"
                "- \"Why was TXN-... flagged?\"\n"
                "- \"Show similar suspicious transactions\"\n"
                "- \"Compare TXN-A and TXN-B\"\n"
                "- \"Which customers have the highest risk?\""
            ),
            "intent": "unrecognized",
            "citations": [],
            "matches": [],
            "auto_block_executed": False,
            "generated_at": now_iso,
        }

    # 4b. Open alerts & platform status summary
    total_tx = int((await db.execute(select(func.count(Transaction.id)))).scalar_one() or 0)
    open_alerts = int(
        (
            await db.execute(
                select(func.count(FraudAlert.id)).where(FraudAlert.status == "open")
            )
        ).scalar_one()
        or 0
    )
    high_cnt = int(
        (
            await db.execute(
                select(func.count(FraudPrediction.id)).where(FraudPrediction.risk_score >= 70)
            )
        ).scalar_one()
        or 0
    )
    recent_alerts = (
        await db.execute(
            select(Transaction, FraudPrediction, FraudAlert)
            .join(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
            .join(FraudAlert, FraudAlert.transaction_pk == Transaction.id)
            .where(FraudAlert.status == "open")
            .order_by(desc(FraudAlert.risk_score), desc(FraudAlert.created_at))
            .limit(5)
        )
    ).all()
    alert_matches = [
        {
            "transaction_id": t.transaction_id,
            "customer_id": t.customer_code,
            "amount": round(float(t.amount), 2),
            "risk_score": int(p.risk_score),
            "risk_category": str(p.risk_category),
            "location": t.location,
            "status": a.status,
        }
        for t, p, a in recent_alerts
    ]
    return {
        "reply": (
            f"Database summary: **{total_tx}** analyzed transactions, **{high_cnt}** high-risk scores (70+), "
            f"and **{open_alerts}** open alerts awaiting human review.\n\n"
            "Try asking: *\"Why was TXN-XXX flagged?\"*, *\"Show similar suspicious transactions\"*, "
            "or *\"Which customers have the highest risk?\"*"
        ),
        "intent": "alerts_summary",
        "citations": ["transactions", "fraud_predictions", "fraud_alerts"],
        "matches": alert_matches,
        "auto_block_executed": False,
        "generated_at": now_iso,
    }
