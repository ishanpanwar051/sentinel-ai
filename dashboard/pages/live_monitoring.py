"""Page 2: Live Transaction Monitoring & Simulated Stream Launcher."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_live_risk_timeline,
    render_empty_state,
    render_error_state,
    render_plotly_chart,
    render_section_header,
)
from dashboard.styles import render_kpi_card


def _generate_live_sim_batch(n: int = 8) -> list[dict]:
    rng = np.random.default_rng()
    customers = ["CUST-1000", "CUST-1001", "CUST-1002", "CUST-1003", "CUST-NEW-LIVE"]
    normal_devices = ["iPhone 15 Pro / iOS 18", "MacBook Pro / Chrome 131"]
    normal_locs = [("New York, US", "198.51.10.42"), ("San Francisco, US", "198.51.20.18")]
    attack_locs = [("Lagos, NG", "198.19.40.77"), ("Bucharest, RO", "198.19.50.99")]

    txs = []
    now = datetime.now(timezone.utc)
    for _ in range(n):
        is_suspicious = rng.random() < 0.28
        cid = str(rng.choice(customers))
        if is_suspicious:
            loc, ip = attack_locs[int(rng.integers(0, len(attack_locs)))]
            txs.append(
                {
                    "transaction_id": f"TXN-LIVE-{uuid.uuid4().hex[:8].upper()}",
                    "customer_id": cid,
                    "amount": round(float(rng.uniform(1400, 6500)), 2),
                    "timestamp": now.replace(hour=int(rng.choice([1, 2, 3, 23]))).isoformat(),
                    "merchant_id": "MRC-CRP-01",
                    "payment_method": str(rng.choice(["crypto_gateway", "wire_transfer"])),
                    "device_info": "Headless Chromium / Automated",
                    "location": loc,
                    "ip_address": ip,
                    "failed_attempts_last_24h": int(rng.integers(1, 5)),
                    "is_synthetic_demo": True,
                }
            )
        else:
            loc, ip = normal_locs[int(rng.integers(0, len(normal_locs)))]
            txs.append(
                {
                    "transaction_id": f"TXN-LIVE-{uuid.uuid4().hex[:8].upper()}",
                    "customer_id": cid,
                    "amount": round(float(rng.uniform(18, 220)), 2),
                    "timestamp": now.isoformat(),
                    "merchant_id": str(rng.choice(["MRC-GROC-01", "MRC-DIN-01", "MRC-RET-01"])),
                    "payment_method": str(rng.choice(["credit_card", "debit_card", "digital_wallet"])),
                    "device_info": normal_devices[int(rng.integers(0, len(normal_devices)))],
                    "location": loc,
                    "ip_address": ip,
                    "failed_attempts_last_24h": 0,
                    "is_synthetic_demo": True,
                }
            )
    return txs


def render_live_monitoring_page(api: SentinelAPIClient, palette: dict[str, str], role: str) -> None:
    render_section_header(
        "Live Transaction Monitoring",
        "Real-time feed from FastAPI. Simulated traffic is explicitly tagged synthetic demo data.",
        badge="REAL-TIME STREAM",
    )

    with st.container(border=True):
        col_a, col_b, col_c = st.columns([1.6, 1, 0.9])
        with col_a:
            batch_size = st.slider("Simulated Stream Batch Size", min_value=3, max_value=20, value=6)
        with col_b:
            st.markdown("<div style='height:1.35rem;'></div>", unsafe_allow_html=True)
            if role in ("admin", "analyst"):
                if st.button("Send Simulated Stream Batch", type="primary", width="stretch"):
                    with st.spinner(f"Scoring batch of {batch_size} simulated transactions..."):
                        try:
                            batch = _generate_live_sim_batch(batch_size)
                            res = api.analyze_batch(batch)
                            st.success(
                                f"Processed {res['total_processed']} simulated transactions "
                                f"({res['flagged_count']} flagged Medium/High Risk)."
                            )
                        except Exception as exc:
                            render_error_state("Stream simulation failed", exc)
            else:
                st.info("Viewer role is read-only; Analyst/Admin can launch simulated streams.")
        with col_c:
            st.markdown("<div style='height:1.35rem;'></div>", unsafe_allow_html=True)
            if st.button("Refresh Live Feed", width="stretch"):
                st.rerun()

    with st.spinner("Loading live scored feed..."):
        try:
            tx_resp = api.list_transactions(limit=60)
        except Exception as exc:
            render_error_state("Could not fetch live transactions", exc)
            return

    items = tx_resp.get("items", [])
    if not items:
        render_empty_state(
            "Live Stream Empty",
            "No live transactions have been persisted yet.",
            "Click 'Send Simulated Stream Batch' above or score a single transaction in Fraud Detection.",
        )
        return

    df = pd.DataFrame(items)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df = df.sort_values("timestamp")

    flagged_cnt = int(df["is_fraud_predicted"].fillna(False).astype(bool).sum())
    total_vol = float(df["amount"].fillna(0.0).sum())
    mean_risk = float(df["risk_score"].fillna(0.0).mean())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Feed Window", f"{len(df):,}", f"Of {tx_resp.get('total', len(df)):,} total stored", tone="accent", palette=palette)
    with k2:
        render_kpi_card("Flagged Fraud", f"{flagged_cnt:,}", f"{(flagged_cnt / max(len(df), 1)) * 100:.1f}% of feed", tone="high", palette=palette)
    with k3:
        render_kpi_card("Feed Volume", f"${total_vol:,.2f}", "Cumulative window exposure", tone="low", palette=palette)
    with k4:
        render_kpi_card("Mean Feed Risk", f"{mean_risk:.1f} / 100", "Average composite score", tone="medium", palette=palette)

    render_plotly_chart(build_live_risk_timeline(items, palette))

    st.markdown("#### Latest Scored Feed")
    display_cols = [
        c
        for c in (
            "transaction_id",
            "customer_id",
            "amount",
            "payment_method",
            "location",
            "risk_score",
            "risk_category",
            "fraud_probability",
            "status",
            "timestamp",
        )
        if c in df.columns
    ]
    st.dataframe(
        df.sort_values("timestamp", ascending=False)[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "transaction_id": st.column_config.TextColumn("Transaction ID"),
            "customer_id": st.column_config.TextColumn("Customer"),
            "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "payment_method": st.column_config.TextColumn("Payment Rail"),
            "location": st.column_config.TextColumn("Location"),
            "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%d"),
            "risk_category": st.column_config.TextColumn("Tier"),
            "fraud_probability": st.column_config.NumberColumn("Fraud Prob", format="%.4f"),
            "status": st.column_config.TextColumn("Status"),
            "timestamp": st.column_config.DatetimeColumn("Timestamp (UTC)", format="YYYY-MM-DD HH:mm"),
        },
    )
