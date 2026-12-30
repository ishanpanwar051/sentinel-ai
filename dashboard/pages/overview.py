"""Section 1: Overview (Executive Summary + Integrated Live Transaction Monitoring)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_fraud_trends_chart,
    build_hourly_activity_patterns_chart,
    build_live_risk_timeline,
    build_merchant_category_patterns_chart,
    build_payment_method_chart,
    build_risk_distribution_chart,
    build_risk_score_histogram,
    build_transaction_volume_chart,
    lucide_icon,
    navigate_to,
    render_empty_state,
    render_error_state,
    render_health_strip,
    render_plotly_chart,
    render_recent_alerts_feed,
    render_section_header,
    render_simulation_notice,
    set_flash,
)
from dashboard.pages.live_monitoring import _generate_live_sim_batch
from dashboard.styles import render_kpi_card


def render_overview_page(
    api: SentinelAPIClient,
    palette: dict[str, str],
    role: str = "viewer",
    health_data: dict | None = None,
) -> None:
    render_section_header(
        "Overview",
        "Operational snapshot across transaction volume, flagged fraud, recent alerts, and live monitoring.",
        icon="layout-dashboard",
    )
    render_simulation_notice()

    q1, q2, q3 = st.columns(3)
    with q1:
        if st.button("Analyze a Transaction", type="primary", width="stretch", key="ov_go_analyze"):
            navigate_to("Transaction Analysis")
    with q2:
        if st.button("Review Fraud Alerts", width="stretch", key="ov_go_alerts"):
            navigate_to("Fraud Alerts")
    with q3:
        if st.button("Explore Customers", width="stretch", key="ov_go_customers"):
            navigate_to("Customers")

    with st.spinner("Loading overview metrics..."):
        try:
            ov = api.get_overview()
        except Exception as exc:
            render_error_state(
                "Failed to load overview analytics",
                exc,
                "Verify FastAPI connectivity and active session token.",
            )
            return

    # Exactly 4 major KPI cards for clean executive hierarchy
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Transactions",
            f"{ov['total_transactions']:,}",
            f"Genuine cleared: {ov['genuine_transactions']:,}",
            tone="accent",
            palette=palette,
            icon_svg=lucide_icon("activity", size=14, color=palette["muted"]),
        )
    with k2:
        render_kpi_card(
            "Flagged Fraud",
            f"{ov['fraudulent_transactions']:,}",
            f"Detection rate: {ov['fraud_detection_rate'] * 100:.2f}%",
            tone="high",
            palette=palette,
            icon_svg=lucide_icon("alert-triangle", size=14, color=palette["muted"]),
        )
    with k3:
        render_kpi_card(
            "Fraud Exposure",
            f"${ov['fraud_amount']:,.2f}",
            f"Open alerts: {ov.get('open_alerts_count', 0):,} · Sim-blocked: {ov.get('simulated_blocked_count', 0):,}",
            tone="high",
            palette=palette,
            icon_svg=lucide_icon("dollar-sign", size=14, color=palette["muted"]),
        )
    with k4:
        avg_risk = float(ov["average_risk_score"])
        risk_tone = "low" if avg_risk <= 29 else ("medium" if avg_risk <= 69 else "high")
        render_kpi_card(
            "Avg Risk Score",
            f"{avg_risk:.1f} / 100",
            "Composite index (not probability)",
            tone=risk_tone,
            palette=palette,
            icon_svg=lucide_icon("gauge", size=14, color=palette["muted"]),
        )

    if health_data is None:
        try:
            health_data = api.health()
        except Exception:
            health_data = None

    if health_data:
        render_health_strip(health_data)

    if ov.get("data_is_empty"):
        render_empty_state(
            "No Analyzed Transactions Yet",
            "Activity charts, fraud distributions, and recent alerts populate automatically once transactions are scored.",
            "Open Transaction Analysis or launch a simulated stream batch below.",
        )
    else:
        trends = ov.get("fraud_trends", [])
        dist = ov.get("risk_distribution", {})

        c_act, c_dist = st.columns([1.55, 1])
        with c_act:
            with st.container(border=True):
                render_plotly_chart(build_transaction_volume_chart(trends, palette))
        with c_dist:
            with st.container(border=True):
                render_plotly_chart(build_risk_distribution_chart(dist, palette))

        # Recent Alerts + Secondary Trend Row
        col_alerts, col_trend = st.columns([1.05, 1.35])
        with col_alerts:
            render_section_header(
                "Recent Fraud Alerts",
                "Latest Medium and High Risk items awaiting analyst review.",
                icon="shield-alert",
            )
            try:
                alerts_resp = api.list_alerts(limit=6)
                render_recent_alerts_feed(alerts_resp.get("items", []))
            except Exception as exc:
                render_error_state("Could not load recent alerts", exc)

        with col_trend:
            with st.container(border=True):
                render_plotly_chart(build_fraud_trends_chart(trends, palette))

    # Integrated Live Transaction Monitoring section (consolidated from former Page 2)
    st.divider()
    render_section_header(
        "Live Transaction Monitoring",
        "Inspect recent real-time scored traffic or launch a clearly tagged synthetic batch.",
        badge="SIMULATED FEED",
        icon="zap",
    )

    with st.container(border=True):
        s_col, b1, b2 = st.columns([1.6, 1.05, 0.85])
        with s_col:
            batch_size = st.slider(
                "Simulated Batch Size",
                min_value=3,
                max_value=20,
                value=6,
                key="ov_live_batch_size",
            )
        with b1:
            st.markdown("<div style='height:1.35rem;'></div>", unsafe_allow_html=True)
            if role in ("admin", "analyst"):
                if st.button("Send Simulated Batch", type="primary", width="stretch"):
                    with st.spinner(f"Scoring {batch_size} simulated transactions..."):
                        try:
                            batch = _generate_live_sim_batch(batch_size)
                            res = api.analyze_batch(batch)
                            set_flash(
                                "success",
                                f"Scored {res['total_processed']} simulated transactions "
                                f"({res['flagged_count']} flagged Medium/High Risk).",
                            )
                            st.rerun()
                        except Exception as exc:
                            render_error_state("Stream simulation failed", exc)
            else:
                st.caption("Analyst or Admin role required to send simulated batches.")
        with b2:
            st.markdown("<div style='height:1.35rem;'></div>", unsafe_allow_html=True)
            if st.button("Refresh Feed", width="stretch"):
                st.rerun()

    tx_items: list[dict] = []
    tx_total = 0
    with st.spinner("Loading live scored feed..."):
        try:
            tx_resp = api.list_transactions(limit=60)
            tx_items = tx_resp.get("items", [])
            tx_total = int(tx_resp.get("total", len(tx_items)))
        except Exception as exc:
            render_error_state("Could not fetch live transaction feed", exc)
            return

    if not tx_items:
        render_empty_state(
            "Live Feed Empty",
            "No scored transactions are stored yet.",
            "Click Send Simulated Batch above or score a single transaction in Transaction Analysis.",
        )
        return

    df_live = pd.DataFrame(tx_items)
    df_live["timestamp"] = pd.to_datetime(df_live["timestamp"], format="ISO8601", utc=True)

    with st.container(border=True):
        render_plotly_chart(build_live_risk_timeline(tx_items, palette))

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
        if c in df_live.columns
    ]
    st.caption(f"Showing latest {len(df_live):,} of {tx_total:,} persisted transactions.")
    st.dataframe(
        df_live.sort_values("timestamp", ascending=False)[display_cols].head(20),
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
            "timestamp": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm"),
        },
    )

    with st.expander("Additional Breakdown Charts (Score Histogram, Payment Rails, Hours & Categories)"):
        p1, p2 = st.columns(2)
        with p1:
            render_plotly_chart(build_risk_score_histogram(tx_items, palette))
        with p2:
            render_plotly_chart(
                build_payment_method_chart(ov.get("payment_method_breakdown", []), palette)
            )
        p3, p4 = st.columns(2)
        with p3:
            render_plotly_chart(build_hourly_activity_patterns_chart(tx_items, palette))
        with p4:
            render_plotly_chart(build_merchant_category_patterns_chart(tx_items, palette))
