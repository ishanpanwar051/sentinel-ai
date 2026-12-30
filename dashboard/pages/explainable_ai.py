"""Page 8: Explainable AI (Global & Local SHAP Attribution Analysis)."""

from __future__ import annotations

import html

import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_global_shap_chart,
    build_shap_direction_chart,
    build_shap_local_chart,
    render_empty_state,
    render_error_state,
    render_plotly_chart,
    render_section_header,
    render_shap_factor_columns,
)
from dashboard.styles import clean_html, render_risk_badge


def render_explainable_ai_page(api: SentinelAPIClient, palette: dict[str, str]) -> None:
    render_section_header(
        "Explainable AI (SHAP)",
        "Global feature importance and per-transaction attributions grounded in the active classifier.",
        icon="sparkles",
    )

    with st.spinner("Loading global SHAP feature importance..."):
        try:
            global_shap = api.get_global_shap()
        except Exception as exc:
            render_error_state("Failed to fetch global SHAP importance", exc)
            return

    features = global_shap.get("features", [])
    if features:
        c_imp, c_dir = st.columns([1.12, 1])
        with c_imp:
            render_plotly_chart(build_global_shap_chart(features, palette, top_n=15))
        with c_dir:
            render_plotly_chart(build_shap_direction_chart(features, palette, top_n=12))
    else:
        render_empty_state(
            "Global SHAP Importance Not Available",
            "Global SHAP attributions have not been generated for the active model yet.",
            "Run the Phase 6 / Phase 4 training & explainability pipeline to compute held-out SHAP summaries.",
        )

    limitations = global_shap.get("limitations", [])
    if limitations:
        with st.expander("SHAP Attribution Methodology & Limitations"):
            for lim in limitations:
                st.write(f"- {lim}")

    st.divider()
    render_section_header(
        "Individual Transaction SHAP Breakdown",
        "Select any scored transaction to inspect its positive and negative risk drivers.",
    )

    with st.spinner("Loading analyzed transactions..."):
        try:
            txs = api.list_transactions(limit=50).get("items", [])
        except Exception as exc:
            render_error_state("Could not fetch transactions", exc)
            return

    if not txs:
        render_empty_state(
            "No Analyzed Transactions Found",
            "Score at least one transaction to inspect per-transaction SHAP waterfall & factor attributions.",
            "Use Fraud Detection or Live Transaction Monitoring to submit transactions.",
        )
        return

    selected_id = st.selectbox(
        "Select Analyzed Transaction",
        [t["transaction_id"] for t in txs],
        format_func=lambda tid: f"{tid} (Risk: {next(x['risk_score'] for x in txs if x['transaction_id'] == tid)}/100)",
    )
    if selected_id:
        with st.spinner(f"Fetching SHAP attribution for {selected_id}..."):
            try:
                detail = api.get_transaction(selected_id)
            except Exception as exc:
                render_error_state(f"Could not inspect {selected_id}", exc)
                return

        shap_exp = detail["shap_explanation"]
        st.markdown(
            clean_html(
                f"""
                <div class="sentinel-surface">
                <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.65rem;">
                <div style="font-weight:700;font-size:1.0rem;">
                {html.escape(str(detail['transaction_id']))}
                <span style="opacity:0.55;margin:0 0.4rem;">&middot;</span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.86rem;">Calibrated Prob: {detail['fraud_probability']:.2%}</span>
                <span style="opacity:0.55;margin:0 0.4rem;">&middot;</span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.86rem;">Confidence: {detail['prediction_confidence']:.1%}</span>
                </div>
                <div>
                <span class="risk-badge risk-accent">Score {int(detail['risk_score'])}/100</span>
                &nbsp;{render_risk_badge(detail['risk_category'])}
                &nbsp;<span class="risk-badge risk-accent">{html.escape(str(detail['prediction_result']))}</span>
                </div>
                </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        st.info(shap_exp["explanation_summary"])
        c1, c2 = st.columns([1.35, 1])
        with c1:
            render_plotly_chart(
                build_shap_local_chart(shap_exp["all_contributions"], palette, top_n=12)
            )
        with c2:
            render_shap_factor_columns(shap_exp)
