"""Section 2: Transaction Analysis (Simple Form + Advanced Options + Batch JSON)."""

from __future__ import annotations

import html
import json
import uuid
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_risk_gauge,
    build_shap_local_chart,
    lucide_icon,
    render_alert_banner,
    render_dual_score_panel,
    render_error_state,
    render_plotly_chart,
    render_section_header,
    render_shap_factor_columns,
    render_simulation_notice,
    render_surface_card,
    render_top_indicators,
    set_flash,
)
from dashboard.styles import clean_html, render_kpi_card, render_risk_badge


def render_fraud_detection_page(api: SentinelAPIClient, palette: dict[str, str], role: str) -> None:
    render_section_header(
        "Transaction Analysis",
        "Evaluate an individual transaction or batch payload with calibrated ML, behavioural signals, and SHAP.",
        icon="scan-search",
    )
    render_simulation_notice()

    if role not in ("admin", "analyst"):
        render_alert_banner(
            "medium",
            "Read-Only Role",
            "Viewer accounts cannot submit transactions for scoring. Sign in as Analyst or Admin.",
        )
        return

    tab_single, tab_batch = st.tabs(["Single Transaction", "Batch JSON Scoring"])

    with tab_single:
        p_col1, p_col2, p_col3 = st.columns(3)
        if p_col1.button("Preset: Normal Purchase", width="stretch"):
            st.session_state["tx_preset"] = {
                "customer_id": "CUST-1000",
                "amount": 68.40,
                "merchant_id": "MRC-GROC-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro / iOS 18",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
                "failed": 0,
            }
            st.session_state["tx_preset_ver"] = st.session_state.get("tx_preset_ver", 0) + 1
            st.rerun()
        if p_col2.button("Preset: Account Takeover", width="stretch"):
            st.session_state["tx_preset"] = {
                "customer_id": "CUST-1000",
                "amount": 4250.00,
                "merchant_id": "MRC-CRP-01",
                "payment_method": "crypto_gateway",
                "device_info": "Headless Chromium / Automated",
                "location": "Lagos, NG",
                "ip_address": "198.19.40.88",
                "failed": 4,
            }
            st.session_state["tx_preset_ver"] = st.session_state.get("tx_preset_ver", 0) + 1
            st.rerun()
        if p_col3.button("Preset: Cold-Start Customer", width="stretch"):
            st.session_state["tx_preset"] = {
                "customer_id": f"CUST-NEW-{uuid.uuid4().hex[:4].upper()}",
                "amount": 240.00,
                "merchant_id": "MRC-RET-01",
                "payment_method": "digital_wallet",
                "device_info": "Windows 11 / Edge 131",
                "location": "London, UK",
                "ip_address": "203.0.113.15",
                "failed": 0,
            }
            st.session_state["tx_preset_ver"] = st.session_state.get("tx_preset_ver", 0) + 1
            st.rerun()

        preset = st.session_state.get(
            "tx_preset",
            {
                "customer_id": "CUST-1000",
                "amount": 125.00,
                "merchant_id": "MRC-RET-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro / iOS 18",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
                "failed": 0,
            },
        )
        ver = st.session_state.get("tx_preset_ver", 0)

        with st.form("single_tx_form"):
            st.markdown("##### Transaction Details")
            b1, b2, b3 = st.columns(3)
            tx_id = b1.text_input(
                "Transaction ID",
                value=f"TXN-UI-{uuid.uuid4().hex[:8].upper()}",
                key=f"fd_txid_{ver}",
            )
            customer_id = b2.text_input(
                "Customer ID", value=preset["customer_id"], key=f"fd_cid_{ver}"
            )
            amount = b3.number_input(
                "Amount (USD)",
                min_value=0.01,
                max_value=10_000_000.0,
                value=float(preset["amount"]),
                key=f"fd_amt_{ver}",
            )

            b4, b5 = st.columns(2)
            pm_options = [
                "credit_card",
                "debit_card",
                "digital_wallet",
                "wire_transfer",
                "crypto_gateway",
            ]
            pm_labels = {
                "credit_card": "Credit Card",
                "debit_card": "Debit Card",
                "digital_wallet": "Digital Wallet",
                "wire_transfer": "Wire Transfer",
                "crypto_gateway": "Crypto Gateway",
            }
            pm_idx = pm_options.index(preset["payment_method"]) if preset["payment_method"] in pm_options else 0
            payment_method = b4.selectbox(
                "Payment Method",
                pm_options,
                index=pm_idx,
                format_func=lambda k: pm_labels.get(k, k),
                key=f"fd_pm_{ver}",
            )
            merchant_id = b5.text_input(
                "Merchant ID", value=preset["merchant_id"], key=f"fd_mid_{ver}"
            )

            st.caption(
                f"Active advanced defaults — Device: `{preset['device_info']}` · "
                f"Location: `{preset['location']}` · IP: `{preset['ip_address']}` · "
                f"Failed (24h): `{preset['failed']}`"
            )
            with st.expander("Advanced Options (Device, Location, IP Address, Failed Attempts)"):
                a1, a2 = st.columns(2)
                device_info = a1.text_input(
                    "Device", value=preset["device_info"], key=f"fd_dev_{ver}"
                )
                location = a2.text_input(
                    "Location", value=preset["location"], key=f"fd_loc_{ver}"
                )
                a3, a4 = st.columns(2)
                ip_address = a3.text_input(
                    "IP Address", value=preset["ip_address"], key=f"fd_ip_{ver}"
                )
                failed_attempts = a4.number_input(
                    "Failed Attempts (24h)",
                    min_value=0,
                    max_value=50,
                    value=int(preset["failed"]),
                    key=f"fd_fail_{ver}",
                )

            submitted = st.form_submit_button(
                "Analyze Transaction with SentinelAI", type="primary"
            )

        if submitted:
            payload = {
                "transaction_id": tx_id.strip(),
                "customer_id": customer_id.strip(),
                "amount": float(amount),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "merchant_id": merchant_id.strip(),
                "payment_method": payment_method,
                "device_info": device_info.strip(),
                "location": location.strip(),
                "ip_address": ip_address.strip(),
                "failed_attempts_last_24h": int(failed_attempts),
                "is_synthetic_demo": True,
                "include_counterfactuals": True,
            }
            with st.spinner("Scoring transaction with ML, anomaly detection, behaviour & SHAP..."):
                try:
                    res = api.analyze_transaction(payload)
                    st.session_state["last_analysis_result"] = res
                    # Preserve user edits while rotating to a fresh Transaction ID to avoid 409 duplicates on re-submit
                    st.session_state["tx_preset"] = {
                        "customer_id": customer_id.strip(),
                        "amount": float(amount),
                        "merchant_id": merchant_id.strip(),
                        "payment_method": payment_method,
                        "device_info": device_info.strip(),
                        "location": location.strip(),
                        "ip_address": ip_address.strip(),
                        "failed": int(failed_attempts),
                    }
                    st.session_state["tx_preset_ver"] = st.session_state.get("tx_preset_ver", 0) + 1
                    set_flash(
                        "success",
                        f"Scored {res['transaction_id']} ({res['risk_category']} · {res['risk_score']}/100). "
                        "A fresh Transaction ID is ready for your next test.",
                    )
                    st.rerun()
                except Exception as exc:
                    render_error_state("Analysis failed", exc)

        if "last_analysis_result" in st.session_state:
            res = st.session_state["last_analysis_result"]
            st.divider()
            render_section_header(
                f"Assessment — {res['transaction_id']}",
                f"Active model: {res['model_name']} ({res['model_version']}) · Calibration: {res.get('calibration_method')}",
                icon="shield-check",
            )

            # Clear separation: Calibrated Probability vs Composite Risk Score (0-100)
            render_dual_score_panel(
                fraud_probability=float(res["fraud_probability"]),
                risk_score=int(res["risk_score"]),
                is_calibrated=bool(res.get("is_probability_calibrated", False)),
                calibration_method=res.get("calibration_method"),
            )

            action_label = str(res.get("recommended_action", "APPROVE")).replace("_", " ").title()
            action_tone = (
                "high"
                if "BLOCK" in str(res.get("recommended_action", ""))
                else ("medium" if "REVIEW" in str(res.get("recommended_action", "")) else "low")
            )
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_kpi_card(
                    "Risk Category",
                    str(res["risk_category"]),
                    f"Verdict: {res['prediction_result']}",
                    tone="high" if res["risk_category"] == "High Risk" else ("medium" if res["risk_category"] == "Medium Risk" else "low"),
                    palette=palette,
                    icon_svg=lucide_icon("shield", size=14, color=palette["muted"]),
                )
            with c2:
                render_kpi_card(
                    "Confidence",
                    f"{res['prediction_confidence']:.1%}",
                    str(res.get("confidence_band") or "Uncertainty-aware"),
                    tone="accent",
                    palette=palette,
                    icon_svg=lucide_icon("check-circle", size=14, color=palette["muted"]),
                )
            with c3:
                render_kpi_card(
                    "Recommended Action",
                    action_label,
                    "Human approval required" if res.get("alert_created") else "Simulation only",
                    tone=action_tone,
                    palette=palette,
                    icon_svg=lucide_icon("lock", size=14, color=palette["muted"]),
                )
            with c4:
                beh_score = int(res["behavioural_analysis"].get("behavioural_risk_score", 0))
                render_kpi_card(
                    "Anomaly / Behaviour",
                    f"{res['anomaly_score']:.2f} / {beh_score}",
                    f"Status: {res['behavioural_analysis'].get('history_status', 'N/A')}",
                    tone="medium" if beh_score >= 30 else "low",
                    palette=palette,
                    icon_svg=lucide_icon("activity", size=14, color=palette["muted"]),
                )

            st.markdown("##### Top 3 Risk Indicators")
            render_top_indicators(res)

            md = res.get("model_disagreement") or {}
            unc = res.get("uncertainty") or {}
            if md.get("available") or unc:
                u1, u2 = st.columns(2)
                with u1:
                    if md.get("available"):
                        st.info(
                            f"**Champion vs Shadow Disagreement (`{md.get('level')}`):** "
                            f"Champion `{float(md.get('champion_probability') or 0):.2%}` vs "
                            f"{md.get('shadow_model_name')} `{float(md.get('shadow_probability') or 0):.2%}` "
                            f"(Δ `{float(md.get('absolute_difference') or 0):.2%}`)"
                        )
                with u2:
                    if unc:
                        st.caption(
                            f"**Heuristic Uncertainty Band:** `{float(unc.get('lower_bound') or 0):.2%}` – "
                            f"`{float(unc.get('upper_bound') or 0):.2%}` · {unc.get('note', '')}"
                        )

            cf = res.get("counterfactuals") or {}
            if cf and cf.get("scenarios"):
                with st.expander("Hypothetical What-If Scenarios (Counterfactual Sensitivity — Non-Evasive)"):
                    st.caption(str(cf.get("disclaimer") or ""))
                    st.dataframe(pd.DataFrame(cf["scenarios"]), width="stretch", hide_index=True)

            left, right = st.columns([1, 1.45])
            with left:
                with st.container(border=True):
                    render_plotly_chart(build_risk_gauge(int(res["risk_score"]), palette))
                    st.markdown(
                        clean_html(
                            f"""
                            <div style="text-align:center;padding-bottom:0.35rem;">
                            {render_risk_badge(res["risk_category"])}
                            <span class="risk-badge risk-neutral" style="margin-left:0.3rem;">{html.escape(str(res["prediction_result"]))}</span>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )
                    st.caption(str(res.get("risk_score_note") or ""))

                if res.get("alert_created"):
                    render_alert_banner(
                        "medium",
                        f"Fraud Alert #{res['alert_id']} Created",
                        "Queued for review in Fraud Alerts. Simulated blocking requires explicit human confirmation.",
                    )

                beh = res["behavioural_analysis"]
                if not beh["behavioural_analysis_available"]:
                    render_alert_banner("medium", "Insufficient Behavioural History", beh["message"])
                else:
                    devs = beh.get("detected_deviations") or []
                    render_surface_card(
                        "Behavioural Insights",
                        [("Baseline Status", str(beh.get("history_status", "AVAILABLE"))), ("Behavioural Score", f"{beh.get('behavioural_risk_score', 0)} / 100")]
                        + [(f"Deviation {i + 1}", str(d)) for i, d in enumerate(devs[:4])],
                        icon="users",
                    )

            with right:
                with st.container(border=True):
                    st.markdown("##### SHAP Explanation")
                    st.info(res["explanation_summary"])
                    render_plotly_chart(
                        build_shap_local_chart(res["shap_explanation"]["all_contributions"], palette)
                    )
                    render_shap_factor_columns(res["shap_explanation"])

            indicators = (res["behavioural_analysis"] or {}).get("risk_indicators") or {}
            if indicators:
                with st.expander("All Behavioural Risk Indicators Breakdown"):
                    ind_rows = [
                        {
                            "Indicator": name.replace("_", " ").title(),
                            "Triggered": bool(info.get("triggered")),
                            "Severity": str(info.get("severity", "none")).upper(),
                            "Score Impact": info.get("score_contribution"),
                            "Detail": info.get("reason") or "Within baseline",
                        }
                        for name, info in indicators.items()
                    ]
                    st.dataframe(pd.DataFrame(ind_rows), width="stretch", hide_index=True)

    with tab_batch:
        st.caption(
            "Submit a JSON array of simulated transactions (1–200 items). Sorted chronologically before scoring."
        )
        if st.button("Load 2-Transaction Example (Normal + Suspicious)", key="fd_load_batch_ex"):
            now_iso = datetime.now(timezone.utc).isoformat()
            st.session_state["fd_batch_text"] = json.dumps(
                [
                    {
                        "transaction_id": f"TXN-BATCH-OK-{uuid.uuid4().hex[:6].upper()}",
                        "customer_id": "CUST-1001",
                        "amount": 64.50,
                        "timestamp": now_iso,
                        "merchant_id": "MRC-GROC-01",
                        "payment_method": "credit_card",
                        "device_info": "Samsung Galaxy S24 / Android 15",
                        "location": "San Francisco, US",
                        "ip_address": "198.51.20.14",
                        "failed_attempts_last_24h": 0,
                        "is_synthetic_demo": True,
                    },
                    {
                        "transaction_id": f"TXN-BATCH-RSK-{uuid.uuid4().hex[:6].upper()}",
                        "customer_id": "CUST-1000",
                        "amount": 4250.0,
                        "timestamp": now_iso,
                        "merchant_id": "MRC-CRP-01",
                        "payment_method": "crypto_gateway",
                        "device_info": "Headless Chromium / Automated",
                        "location": "Lagos, NG",
                        "ip_address": "198.19.40.88",
                        "failed_attempts_last_24h": 4,
                        "is_synthetic_demo": True,
                    },
                ],
                indent=2,
            )
            st.rerun()

        if "fd_batch_text" not in st.session_state:
            st.session_state["fd_batch_text"] = json.dumps(
                [
                    {
                        "transaction_id": f"TXN-BATCH-{uuid.uuid4().hex[:6].upper()}",
                        "customer_id": "CUST-1001",
                        "amount": 95.0,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "merchant_id": "MRC-RET-01",
                        "payment_method": "credit_card",
                        "device_info": "Samsung Galaxy S24 / Android 15",
                        "location": "San Francisco, US",
                        "ip_address": "198.51.20.14",
                        "failed_attempts_last_24h": 0,
                        "is_synthetic_demo": True,
                    }
                ],
                indent=2,
            )
        batch_text = st.text_area("Batch Transactions JSON", key="fd_batch_text", height=220)
        if st.button("Score Batch Chronologically", type="primary"):
            with st.spinner("Scoring batch chronologically..."):
                try:
                    parsed = json.loads(batch_text)
                    if not isinstance(parsed, list):
                        raise ValueError("Payload must be a JSON list of transaction objects.")
                    out = api.analyze_batch(parsed)
                    st.success(
                        f"Batch complete: {out['total_processed']} scored, {out['flagged_count']} flagged."
                    )
                    st.dataframe(pd.DataFrame(out["results"]), width="stretch", hide_index=True)
                except Exception as exc:
                    render_error_state("Batch scoring failed", exc)
