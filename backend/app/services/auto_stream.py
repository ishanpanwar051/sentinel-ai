"""
Background Auto-Pilot simulated transaction stream (demo mode only, never runs in prod/test).

Safety invariants:
- Strictly synthetic (`is_synthetic_demo=true`).
- Hard event cap (`AUTO_STREAM_MAX_EVENTS`) protects local disk space.
- Pre-generates Investigation Briefs for High Risk alerts so analysts open ready reports.
- NEVER auto-blocks transactions; human approval remains mandatory for `simulated_blocked`.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.app.core.config import get_settings
from backend.app.database.session import AsyncSessionLocal
from backend.app.schemas.contracts import PreviousTransactionItem, TransactionAnalyzeRequest
from backend.app.services.assistant_service import run_investigation_assistant
from backend.app.services.prediction_service import analyze_and_persist_transaction

logger = logging.getLogger("sentinel.autostream")

_MAX_CACHED_BRIEFS = 100


class DemoAutoStreamService:
    """Manages an optional background task scoring simulated transactions end-to-end."""

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._paused: bool = False
        self._enabled: bool = False
        self._interval_seconds: float = 10.0
        self._max_events: int = 200
        self._generated_count: int = 0
        self._flagged_count: int = 0
        self._cap_reached: bool = False
        self._latest_tx: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._brief_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def cache_brief(self, transaction_id: str, brief: dict[str, Any]) -> None:
        self._brief_cache[transaction_id] = brief
        self._brief_cache.move_to_end(transaction_id)
        while len(self._brief_cache) > _MAX_CACHED_BRIEFS:
            self._brief_cache.popitem(last=False)

    def get_cached_brief(self, transaction_id: str) -> dict[str, Any] | None:
        return self._brief_cache.get(transaction_id)

    def status(self) -> dict[str, Any]:
        running = bool(
            self._enabled
            and self._task is not None
            and not self._task.done()
            and not self._paused
            and not self._cap_reached
        )
        return {
            "enabled": self._enabled,
            "running": running,
            "paused": self._paused,
            "cap_reached": self._cap_reached,
            "interval_seconds": self._interval_seconds,
            "generated_count": self._generated_count,
            "flagged_count": self._flagged_count,
            "max_events": self._max_events,
            "latest_tx": self._latest_tx,
            "last_error": self._last_error,
        }

    def set_paused(self, paused: bool) -> dict[str, Any]:
        self._paused = bool(paused)
        return self.status()

    def start_if_allowed(self) -> None:
        settings = get_settings()
        env = settings.environment.lower()
        if not (settings.demo_mode and settings.enable_demo_auto_stream and env not in ("production", "test")):
            self._enabled = False
            return
        if self._task is not None and not self._task.done():
            return
        self._enabled = True
        self._paused = False
        self._cap_reached = False
        self._interval_seconds = max(5.0, float(settings.auto_stream_interval_seconds))
        self._max_events = max(10, int(settings.auto_stream_max_events))
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="sentinel-demo-autostream")
        logger.info(
            "Started DemoAutoStreamService (interval=%.1fs, max_events=%d).",
            self._interval_seconds,
            self._max_events,
        )

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        self._enabled = False

    def _build_next_payload(self) -> TransactionAnalyzeRequest:
        now = datetime.now(timezone.utc)
        seq = self._generated_count + 1
        tag = now.strftime("%H%M%S")
        tx_id = f"TXN-AUTO-{tag}-{seq:03d}"
        is_fraud_scenario = random.random() < 0.35

        if is_fraud_scenario:
            cust_id = f"CUST-AUTO-ATK-{tag}{seq:02d}"
            prior = [
                PreviousTransactionItem(
                    timestamp=now - timedelta(days=d),
                    amount=round(42.0 + d * 6.0, 2),
                    merchant_id="MRC-GROC-01",
                    merchant_category="groceries",
                    payment_method="credit_card",
                    device_info="iPhone 15 Pro / iOS 18",
                    location="New York, US",
                    ip_address="198.51.10.22",
                    tx_status="completed",
                )
                for d in (1, 3, 6)
            ]
            return TransactionAnalyzeRequest(
                transaction_id=tx_id,
                customer_id=cust_id,
                amount=round(random.uniform(2200.0, 5400.0), 2),
                timestamp=now,
                merchant_id="MRC-CRP-99",
                merchant_category="crypto_exchange",
                payment_method="crypto_gateway",
                device_info="Headless Chromium / Automated",
                location=random.choice(["Lagos, NG", "Bucharest, RO", "Moscow, RU"]),
                ip_address=f"198.19.{random.randint(10, 80)}.{random.randint(10, 240)}",
                failed_attempts_last_24h=random.randint(2, 5),
                previous_transactions=prior,
                is_synthetic_demo=True,
                include_counterfactuals=True,
            )

        cust_num = random.randint(1, 4)
        return TransactionAnalyzeRequest(
            transaction_id=tx_id,
            customer_id=f"CUST-AUTO-GEN-{cust_num}",
            amount=round(random.uniform(18.0, 125.0), 2),
            timestamp=now,
            merchant_id=f"MRC-RET-0{cust_num}",
            merchant_category=random.choice(["groceries", "restaurants", "retail", "utilities"]),
            payment_method=random.choice(["credit_card", "debit_card", "digital_wallet"]),
            device_info="iPhone 15 Pro / iOS 18",
            location="New York, US",
            ip_address="198.51.10.22",
            failed_attempts_last_24h=0,
            is_synthetic_demo=True,
            include_counterfactuals=False,
        )

    async def _run_once(self) -> None:
        if self._generated_count >= self._max_events:
            self._cap_reached = True
            return
        payload = self._build_next_payload()
        async with AsyncSessionLocal() as db:
            scored = await analyze_and_persist_transaction(
                db=db,
                payload=payload,
                actor_email="auto-pilot@sentinelai.dev",
                actor_role="analyst",
                user_id=None,
                client_ip="127.0.0.1",
            )
            self._generated_count += 1
            if scored.risk_score >= 30 or scored.is_fraud_predicted:
                self._flagged_count += 1
            self._latest_tx = {
                "transaction_id": scored.transaction_id,
                "customer_id": scored.customer_id,
                "amount": scored.amount,
                "risk_score": scored.risk_score,
                "risk_category": scored.risk_category,
                "fraud_probability": scored.fraud_probability,
                "alert_created": scored.alert_created,
                "alert_id": scored.alert_id,
                "timestamp": scored.analyzed_at.isoformat(),
            }
            if scored.risk_category == "High Risk" and scored.alert_created:
                try:
                    brief = await run_investigation_assistant(
                        db=db,
                        transaction_id=scored.transaction_id,
                        actor_email="auto-pilot@sentinelai.dev",
                        actor_role="analyst",
                        user_id=None,
                        client_ip="127.0.0.1",
                    )
                    self.cache_brief(scored.transaction_id, brief)
                except Exception as exc:
                    logger.warning("Auto-brief generation failed for %s: %s", scored.transaction_id, exc)
            self._last_error = None

    async def _loop(self) -> None:
        assert self._stop_event is not None
        # Initial short grace period so server finishes startup cleanly
        await asyncio.sleep(3.0)
        while not self._stop_event.is_set():
            if not self._paused and not self._cap_reached:
                try:
                    await self._run_once()
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.warning("Auto-stream tick failed: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval_seconds)
            except TimeoutError:
                pass


auto_stream_service = DemoAutoStreamService()
