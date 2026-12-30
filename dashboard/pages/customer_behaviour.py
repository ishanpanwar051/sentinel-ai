"""Section 5: Customers (Profile Cards, Spending Trends, Devices, Locations & Behavioural AI)."""

from __future__ import annotations

import html
import uuid
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_customer_spending_trajectory,
    lucide_icon,
    render_empty_state,
    render_error_state,
    render_plotly_chart,
    render_section_header,
    render_surface_card,
    render_tag_card,
)
from dashboard.components.charts import _apply_fintech_layout
from dashboard.styles import clean_html, render_kpi_card


def render_customer_behaviour_page(api: SentinelAPIClient, palette: dict[str, str]) -> None:
    render_section_header(
        "Customers",
        "Customer profile cards, spending trends, common devices/locations, and causal behavioural risk baselines.",
        icon="users",
    )

    with st.spinner("Loading customer directory..."):
        try:
            cust_resp = api.list_customers(limit=100)
            customers = cust_resp.get("items", [])
            known_ids = [c["customer_id"] for c in customers]
        except Exception as exc:
            render_error_state("Could not fetch customers", exc)
            return

    pending_cid = st.session_state.pop("_cust_pending_cid", None)
    if pending_cid and pending_cid in known_ids:
        st.session_state["cust_select_box"] = pending_cid
        st.session_state["cust_manual_box"] = ""

    with st.container(border=True):
        c_sel, c_custom = st.columns([1.25, 1])
        selected = c_sel.selectbox(
            "Select Customer Profile",
            known_ids if known_ids else ["(none)"],
            key="cust_select_box",
        )
        manual_id = c_custom.text_input(
            "Or Look Up Any Customer ID",
            placeholder="Test cold-start account, e.g. CUST-NEW-01",
            key="cust_manual_box",
        )
    target_cid = manual_id.strip() or (selected if selected != "(none)" else "")

    # Interactive directory of top customer profile cards
    if customers:
        shown = customers[:4]
        cols = st.columns(len(shown))
        for idx, cust in enumerate(shown):
            cid = str(cust.get("customer_id", ""))
            active_cls = " sx-cust-card-active" if cid == target_cid else ""
            with cols[idx]:
                st.markdown(
                    clean_html(
                        f"""
                        <div class="sx-cust-card{active_cls}">
                        <div class="sx-cust-id">{html.escape(cid)}</div>
                        <div class="sx-cust-meta">{int(cust.get('tx_count') or 0):,} txns · Avg ${float(cust.get('avg_amount') or 0):,.2f}</div>
                        <div class="sx-cust-meta">Max ${float(cust.get('max_amount') or 0):,.2f}</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Viewing" if cid == target_cid else "View Profile",
                    key=f"cust_card_btn_{cid}",
                    disabled=(cid == target_cid),
                    width="stretch",
                ):
                    st.session_state["_cust_pending_cid"] = cid
                    st.rerun()

    if not target_cid:
        render_empty_state(
            "No Customer Profiles Yet",
            "Customer behavioural baselines populate automatically once transactions are analyzed.",
            "Score transactions from Overview or Transaction Analysis, or enter any ID above to verify cold-start handling.",
        )
        return

    with st.spinner(f"Loading behavioural baseline for {target_cid}..."):
        try:
            profile = api.get_customer_behavior(target_cid)
        except Exception as exc:
            render_error_state("Failed to load customer behaviour", exc)
            return

    if not profile["behavioural_analysis_available"]:
        render_empty_state(
            f"Insufficient History ({profile.get('history_status', 'INSUFFICIENT_HISTORY')})",
            profile["message"],
            "SentinelAI never fabricates missing customer history. Evaluate transactions for this ID to construct a baseline.",
        )
        return

    # 4 core customer profile KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        freq_day = profile.get("tx_frequency_per_day")
        freq_sub = f"{freq_day:.2f} tx / day" if freq_day is not None else "Recorded baseline"
        render_kpi_card(
            "Transactions",
            f"{profile['tx_count']:,}",
            freq_sub,
            tone="accent",
            palette=palette,
            icon_svg=lucide_icon("activity", size=14, color=palette["muted"]),
        )
    with k2:
        min_amt = profile.get("min_amount")
        range_sub = (
            f"Range: ${min_amt:,.2f}–${profile['max_amount']:,.2f}"
            if min_amt is not None and profile.get("max_amount") is not None
            else f"Std: ${profile['std_amount']:,.2f}"
        )
        render_kpi_card(
            "Average Spending",
            f"${profile['avg_amount']:,.2f}",
            range_sub,
            tone="low",
            palette=palette,
            icon_svg=lucide_icon("dollar-sign", size=14, color=palette["muted"]),
        )
    with k3:
        rolling_7d = (profile.get("rolling_stats") or {}).get("rolling_7d_spend")
        roll_sub = f"7d spend: ${rolling_7d:,.2f}" if rolling_7d is not None else "Peak observed"
        render_kpi_card(
            "Maximum Spending",
            f"${profile['max_amount']:,.2f}",
            roll_sub,
            tone="medium",
            palette=palette,
            icon_svg=lucide_icon("credit-card", size=14, color=palette["muted"]),
        )
    with k4:
        typ = profile["typical_hour_utc"]
        hrs = profile.get("typical_hours_utc") or []
        hrs_sub = f"Top hrs: {hrs}" if hrs else "Circular mean"
        if typ is not None:
            total_mins = int(round((float(typ) % 24.0) * 60)) % (24 * 60)
            typ_str = f"{total_mins // 60:02d}:{total_mins % 60:02d} UTC"
        else:
            typ_str = "N/A"
        render_kpi_card(
            "Typical Hour",
            typ_str,
            hrs_sub,
            tone="accent",
            palette=palette,
            icon_svg=lucide_icon("clock", size=14, color=palette["muted"]),
        )

    rolling = profile.get("rolling_stats") or {}
    patterns = profile.get("spending_patterns") or {}
    wk_ratio = float(patterns.get("weekend_tx_ratio") or 0.0)
    nt_ratio = float(patterns.get("night_tx_ratio") or 0.0)

    col_d, col_l, col_p = st.columns(3)
    with col_d:
        render_tag_card("Common Devices", list(profile.get("common_devices") or [])[:6], icon="monitor")
    with col_l:
        locs = [str(x) for x in (profile.get("common_locations") or [])[:5]]
        ips = [f"IP: {x}" for x in (profile.get("common_ip_prefixes") or [])[:5]]
        render_tag_card("Common Locations & IPs", locs + ips, icon="map-pin")
    with col_p:
        render_surface_card(
            "Rolling Windows & Patterns",
            [
                ("Baseline Status", str(profile.get("history_status", "AVAILABLE"))),
                ("7d / 30d Count", f"{rolling.get('tx_count_last_7d', 0)} / {rolling.get('tx_count_last_30d', 0)}"),
                ("Weekend Share", f"{wk_ratio:.1%}"),
                ("Night Share", f"{nt_ratio:.1%}"),
            ],
            icon="layers",
        )

    risk_trend = profile.get("risk_trend") or []
    if risk_trend:
        with st.container(border=True):
            rt_df = pd.DataFrame(risk_trend)
            rt_df["timestamp"] = pd.to_datetime(rt_df["timestamp"], format="ISO8601", utc=True)
            fig_rt = px.line(
                rt_df,
                x="timestamp",
                y="risk_score",
                markers=True,
                title=f"Customer Risk Score Timeline — {target_cid}",
                color_discrete_sequence=[palette["accent"]],
            )
            fig_rt.update_layout(
                height=210,
                margin=dict(l=12, r=12, t=34, b=12),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(range=[0, 100], title="Risk (0–100)"),
                xaxis=dict(title=""),
            )
            render_plotly_chart(fig_rt)

    txs = profile.get("recent_transactions", [])
    if txs:
        df = pd.DataFrame(txs)
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            with st.container(border=True):
                render_plotly_chart(
                    build_customer_spending_trajectory(
                        txs,
                        profile.get("avg_amount"),
                        palette,
                        f"Spending Trend — {target_cid}",
                    )
                )

        with c_chart2:
            with st.container(border=True):
                df["hour_utc"] = df["timestamp"].dt.hour
                fig_hr = px.histogram(
                    df,
                    x="hour_utc",
                    nbins=24,
                    color_discrete_sequence=[palette["accent"]],
                )
                fig_hr.update_xaxes(title="Hour (UTC)")
                fig_hr.update_yaxes(title="Transactions")
                render_plotly_chart(
                    _apply_fintech_layout(
                        fig_hr,
                        palette,
                        title="Activity by Hour (UTC)",
                        height=280,
                        show_legend=False,
                    )
                )

        st.markdown("##### Transaction History")
        st.dataframe(
            df.sort_values("timestamp", ascending=False),
            width="stretch",
            hide_index=True,
            column_config={
                "transaction_id": st.column_config.TextColumn("Transaction ID"),
                "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%d"),
                "fraud_probability": st.column_config.NumberColumn("Fraud Prob", format="%.4f"),
                "timestamp": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm"),
            },
        )

    # Non-mutating behavioural risk indicator evaluator
    with st.expander("Test Behavioural Risk Indicators Against This Baseline (Non-Persisting)"):
        with st.form("beh_eval_form"):
            e1, e2, e3 = st.columns(3)
            eval_amt = e1.number_input("Candidate Amount ($)", min_value=1.0, value=2500.0)
            eval_dev = e2.text_input("Candidate Device", value="Headless Chromium / Automated")
            eval_loc = e3.text_input("Candidate Location", value="Lagos, NG")
            e4, e5, e6 = st.columns(3)
            eval_hour = e4.slider("Candidate Hour (UTC)", min_value=0, max_value=23, value=3)
            eval_ip = e5.text_input("Candidate IP", value="198.19.40.99")
            eval_pm = e6.selectbox(
                "Payment Method",
                ["crypto_gateway", "credit_card", "debit_card", "digital_wallet", "wire_transfer"],
            )
            eval_submit = st.form_submit_button("Evaluate Behavioural Risk", type="primary")

        if eval_submit:
            eval_ts = datetime.now(timezone.utc).replace(hour=int(eval_hour))
            with st.spinner("Evaluating behavioural deviations..."):
                try:
                    ev = api.evaluate_customer_behavior(
                        target_cid,
                        {
                            "transaction_id": f"BEH-SIM-{uuid.uuid4().hex[:6].upper()}",
                            "amount": float(eval_amt),
                            "timestamp": eval_ts.isoformat(),
                            "merchant_id": "MRC-CRP-01" if eval_pm == "crypto_gateway" else "MRC-RET-01",
                            "payment_method": eval_pm,
                            "device_info": eval_dev.strip(),
                            "location": eval_loc.strip(),
                            "ip_address": eval_ip.strip(),
                            "failed_attempts_last_24h": 0,
                        },
                    )
                    st.success(
                        f"Behavioural Risk Index: `{ev.get('behavioural_risk_score', 0)}/100` — {ev['message']}"
                    )
                    indicators = ev.get("risk_indicators") or {}
                    if indicators:
                        rows = [
                            {
                                "Indicator": k.replace("_", " ").title(),
                                "Triggered": bool(v.get("triggered")),
                                "Severity": str(v.get("severity", "none")).upper(),
                                "Contribution": v.get("score_contribution", 0),
                                "Reason": v.get("reason") or "Within baseline",
                            }
                            for k, v in indicators.items()
                        ]
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                except Exception as exc:
                    render_error_state("Behaviour evaluation failed", exc)
