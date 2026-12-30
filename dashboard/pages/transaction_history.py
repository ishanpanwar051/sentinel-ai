"""Section 4: Transactions History & Forensic Inspector."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_risk_gauge,
    build_shap_local_chart,
    render_dual_score_panel,
    render_empty_state,
    render_error_state,
    render_plotly_chart,
    render_section_header,
    render_shap_factor_columns,
    render_surface_card,
)
from dashboard.styles import render_risk_badge


def render_transaction_history_page(api: SentinelAPIClient, palette: dict[str, str]) -> None:
    render_section_header(
        "Transactions",
        "Search persisted transactions with server-side pagination, forensic metadata, and SHAP explanations.",
        icon="arrow-left-right",
    )

    with st.container(border=True):
        s_col, f1, f2, f3, f4 = st.columns([1.25, 1.0, 0.85, 0.85, 0.6])
        search_tx = s_col.text_input("Quick Search", placeholder="TXN ID, merchant, or location...")
        customer_filter = f1.text_input("Customer ID", placeholder="e.g. CUST-1000")
        risk_filter = f2.selectbox("Risk Category", ["All", "Low Risk", "Medium Risk", "High Risk"])
        fraud_filter_label = f3.selectbox("Prediction Filter", ["All", "Flagged Only", "Cleared Only"])
        limit = int(f4.selectbox("Page Size", [25, 50, 100, 250], index=1))

    is_fraud_filter: bool | None = None
    if fraud_filter_label == "Flagged Only":
        is_fraud_filter = True
    elif fraud_filter_label == "Cleared Only":
        is_fraud_filter = False

    filter_key = f"{customer_filter.strip()}|{risk_filter}|{fraud_filter_label}|{limit}"
    if st.session_state.get("tx_hist_filter_key") != filter_key:
        st.session_state["tx_hist_filter_key"] = filter_key
        st.session_state["tx_hist_offset"] = 0

    offset = int(st.session_state.get("tx_hist_offset", 0))
    tx_query = search_tx.strip().lower()
    fetch_limit = 500 if tx_query else limit
    fetch_offset = 0 if tx_query else offset

    with st.spinner("Fetching transactions..."):
        try:
            resp = api.list_transactions(
                limit=fetch_limit,
                offset=fetch_offset,
                customer_id=customer_filter.strip() or None,
                risk_category=risk_filter,
                is_fraud_predicted=is_fraud_filter,
            )
        except Exception as exc:
            render_error_state("Failed to load transactions", exc)
            return

    raw_items = resp.get("items", [])
    total = int(resp.get("total", 0))
    if tx_query:
        items = [
            t
            for t in raw_items
            if tx_query in str(t.get("transaction_id", "")).lower()
            or tx_query in str(t.get("merchant_id", "")).lower()
            or tx_query in str(t.get("location", "")).lower()
            or tx_query in str(t.get("customer_id", "")).lower()
        ]
    else:
        items = raw_items

    nav_l, nav_c, nav_r = st.columns([1, 2.5, 1])
    with nav_l:
        if st.button("Previous Page", disabled=(offset <= 0), width="stretch"):
            st.session_state["tx_hist_offset"] = max(offset - limit, 0)
            st.rerun()
    with nav_c:
        start_idx = offset + 1 if items else 0
        end_idx = offset + len(items)
        st.markdown(
            f"<div style='text-align:center;font-size:0.80rem;opacity:0.75;padding-top:0.42rem;'>"
            f"Showing <b>{start_idx}–{end_idx}</b> of <b>{total:,}</b> transactions</div>",
            unsafe_allow_html=True,
        )
    with nav_r:
        if st.button("Next Page", disabled=(offset + len(items) >= total), width="stretch"):
            st.session_state["tx_hist_offset"] = offset + limit
            st.rerun()

    if not items:
        render_empty_state(
            "No Matching Transactions",
            "No persisted transactions match your current filters.",
            "Reset filters above or analyze transactions in Transaction Analysis.",
        )
        return

    df = pd.DataFrame(items)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True, errors="coerce")
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "transaction_id": st.column_config.TextColumn("Transaction ID"),
            "customer_id": st.column_config.TextColumn("Customer"),
            "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "timestamp": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm"),
            "merchant_id": st.column_config.TextColumn("Merchant"),
            "merchant_category": st.column_config.TextColumn("Category"),
            "payment_method": st.column_config.TextColumn("Payment Rail"),
            "device_info": st.column_config.TextColumn("Device"),
            "location": st.column_config.TextColumn("Location"),
            "ip_address": st.column_config.TextColumn("IP Address"),
            "failed_attempts_24h": st.column_config.NumberColumn("Failed (24h)", format="%d"),
            "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%d"),
            "fraud_probability": st.column_config.NumberColumn("Fraud Prob", format="%.4f"),
            "prediction_confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
            "risk_category": st.column_config.TextColumn("Risk Tier"),
            "is_fraud_predicted": st.column_config.CheckboxColumn("Flagged"),
            "is_synthetic_demo": st.column_config.CheckboxColumn("Demo"),
        },
    )

    st.divider()
    render_section_header(
        "Forensic Inspector",
        "Inspect probability vs composite risk score, behavioural findings, and local SHAP attributions.",
        icon="file-text",
    )
    selected_tx = st.selectbox("Select Transaction ID", df["transaction_id"].tolist())
    if selected_tx:
        with st.spinner(f"Loading details for {selected_tx}..."):
            try:
                detail = api.get_transaction(selected_tx)
            except Exception as exc:
                render_error_state("Failed to inspect transaction", exc)
                return

        c1, c2 = st.columns([1.0, 1.45])
        with c1:
            render_dual_score_panel(
                fraud_probability=float(detail["fraud_probability"]),
                risk_score=int(detail["risk_score"]),
                is_calibrated=bool(detail.get("is_probability_calibrated", False)),
                calibration_method=detail.get("calibration_method"),
            )
            with st.container(border=True):
                render_plotly_chart(build_risk_gauge(detail["risk_score"], palette))
                st.markdown(
                    f'<div style="text-align:center;margin-bottom:0.35rem;">'
                    f'{render_risk_badge(detail["risk_category"])} '
                    f'<span class="risk-badge risk-neutral" style="margin-left:0.25rem;">{html.escape(str(detail["prediction_result"]))}</span></div>',
                    unsafe_allow_html=True,
                )
            render_surface_card(
                "Transaction Metadata",
                [
                    ("Confidence", f"{detail['prediction_confidence']:.1%}"),
                    ("Status", str(detail["status"])),
                    ("Payment Rail", str(detail["payment_method"])),
                    ("Device", str(detail.get("device_info") or "N/A")),
                    ("Location", str(detail.get("location") or "N/A")),
                ],
            )
            beh = detail["behavioural_analysis"]
            st.caption(beh["message"])
            if beh.get("detected_deviations"):
                for d in beh["detected_deviations"]:
                    st.write(f"- {d}")
        with c2:
            with st.container(border=True):
                st.info(detail["explanation_summary"])
                render_plotly_chart(
                    build_shap_local_chart(detail["shap_explanation"]["all_contributions"], palette)
                )
                render_shap_factor_columns(detail["shap_explanation"])
