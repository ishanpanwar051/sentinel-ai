"""Page 9: System Health, Production Model Monitoring, Drift, Latency & Audit Logs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_confusion_matrix_chart,
    build_drift_psi_chart,
    build_latency_percentiles_chart,
    build_prediction_distribution_chart,
    render_alert_banner,
    render_empty_state,
    render_error_state,
    render_plotly_chart,
    render_section_header,
    set_flash,
)
from dashboard.styles import render_kpi_card


def render_system_health_page(api: SentinelAPIClient, palette: dict[str, str], role: str) -> None:
    render_section_header(
        "Monitoring & System Health",
        "Infrastructure health, drift diagnostics, latency/error telemetry, delayed ground-truth labels, and audit logs.",
        icon="server",
    )

    with st.spinner("Polling platform health & monitoring telemetry..."):
        try:
            health = api.health()
        except Exception as exc:
            render_error_state("Health endpoint unreachable", exc)
            return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        db = health["database"]
        render_kpi_card(
            "Database",
            "UP" if db["connected"] else "DOWN",
            f"Dialect: {db.get('dialect')}",
            tone="low" if db["connected"] else "high",
            palette=palette,
        )
    with c2:
        rd = health["redis"]
        render_kpi_card(
            "Redis Cache",
            "CONNECTED" if rd["connected"] else "FALLBACK",
            f"Mode: {rd.get('mode')}",
            tone="low" if rd["connected"] else "medium",
            palette=palette,
        )
    with c3:
        ml = health["ml_engine"]
        render_kpi_card(
            "ML Engine",
            "READY" if ml.get("loaded") else "UNLOADED",
            f"{ml.get('model_name', 'N/A')} ({ml.get('model_version', '')})",
            tone="low" if ml.get("loaded") else "high",
            palette=palette,
        )
    with c4:
        mf = health["mlflow"]
        render_kpi_card(
            "MLflow Store",
            "READY" if mf.get("store_ready") else "PENDING",
            f"Mode: {mf.get('mode', 'configured')}",
            tone="low" if mf.get("store_ready") else "medium",
            palette=palette,
        )

    with st.spinner("Loading live monitoring metrics..."):
        try:
            mon = api.get_model_monitoring()
        except Exception as exc:
            render_error_state("Could not load model monitoring telemetry", exc)
            mon = None

    if mon is not None:
        alerts_list = mon.get("health_alerts") or []
        if alerts_list:
            for alert in alerts_list:
                render_alert_banner(
                    str(alert.get("severity", "medium")),
                    str(alert.get("title", "Monitoring Alert")),
                    str(alert.get("detail", "")),
                )

        lat_tel = mon.get("latency_telemetry") or {}
        err_tel = mon.get("api_error_telemetry") or {}
        lbl_perf = mon.get("labeled_performance") or {}
        inf_lat = lat_tel.get("inference_latency_ms") or {}
        inf_p95 = inf_lat.get("p95_ms")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card(
                "Inference P95 Latency",
                f"{inf_p95:.1f} ms" if inf_p95 is not None else "N/A",
                f"Samples: {inf_lat.get('count', 0)}",
                tone="low" if (inf_p95 or 0) <= 250 else "high",
                palette=palette,
            )
        with m2:
            err_rate = float(err_tel.get("api_error_rate") or 0.0)
            err_tone = (
                "high"
                if err_tel.get("api_5xx_count", 0) > 0
                else ("medium" if err_rate >= 0.05 else "low")
            )
            render_kpi_card(
                "API Error Rate",
                f"{err_rate * 100:.2f}%",
                f"{err_tel.get('api_error_count', 0)} errors / {err_tel.get('api_requests_total', 0)} reqs",
                tone=err_tone,
                palette=palette,
            )
        with m3:
            rec = lbl_perf.get("recall")
            render_kpi_card(
                "Labeled Recall",
                f"{rec * 100:.1f}%" if rec is not None else "Awaiting Labels",
                f"Labeled samples: {lbl_perf.get('labeled_count', 0)}",
                tone="low" if (rec is None or rec >= 0.70) else "high",
                palette=palette,
            )
        with m4:
            fpr = lbl_perf.get("false_positive_rate")
            render_kpi_card(
                "Labeled FPR",
                f"{fpr * 100:.2f}%" if fpr is not None else "Awaiting Labels",
                str(lbl_perf.get("status", "AWAITING_LABELS")),
                tone="low" if (fpr is None or fpr <= 0.05) else "high",
                palette=palette,
            )

        p_col, l_col = st.columns(2)
        with p_col:
            pred_dist = mon.get("prediction_distribution") or {}
            if pred_dist.get("probability_histogram"):
                render_plotly_chart(
                    build_prediction_distribution_chart(pred_dist["probability_histogram"], palette)
                )
            else:
                render_empty_state(
                    "No Live Predictions Yet",
                    "Prediction probability distribution populates once transactions are scored.",
                )

        with l_col:
            render_plotly_chart(build_latency_percentiles_chart(lat_tel, palette))

        g_col, e_col = st.columns([1.15, 1])
        with g_col:
            st.markdown("#### Delayed Ground-Truth Recall & FPR")
            if lbl_perf.get("status") == "AVAILABLE":
                st.success(lbl_perf.get("message", ""))
                render_plotly_chart(
                    build_confusion_matrix_chart(
                        lbl_perf.get("confusion_matrix", {}),
                        palette,
                        "Production Labeled Confusion Matrix",
                    )
                )
            else:
                render_empty_state(
                    "Awaiting Verified Fraud Labels",
                    lbl_perf.get("message", "No ground-truth transaction outcomes recorded yet."),
                    "Submit verified chargeback or genuine clearance labels below to track live Recall & FPR.",
                )

            if role in ("admin", "analyst"):
                with (
                    st.expander("Record Ground-Truth Fraud Outcome (Delayed Label Feedback)"),
                    st.form("gt_feedback_form"),
                ):
                    fb_tx = st.text_input("Transaction ID", placeholder="TXN-...")
                    fb_fraud = st.selectbox(
                        "Verified Outcome",
                        [True, False],
                        format_func=lambda v: "Confirmed Fraud" if v else "Verified Genuine",
                    )
                    source_labels = {
                        "chargeback_confirmed": "Chargeback Confirmed",
                        "analyst_verified": "Analyst Verified",
                        "customer_confirmed": "Customer Confirmed",
                    }
                    fb_src = st.selectbox(
                        "Label Source",
                        list(source_labels.keys()),
                        format_func=lambda k: source_labels.get(k, k),
                    )
                    fb_notes = st.text_input("Notes (optional)")
                    if st.form_submit_button("Submit Ground-Truth Label", type="primary"):
                        with st.spinner("Recording ground-truth label..."):
                            try:
                                res = api.submit_ground_truth_label(
                                    transaction_id=fb_tx.strip(),
                                    actual_is_fraud=bool(fb_fraud),
                                    label_source=fb_src,
                                    notes=fb_notes,
                                )
                                set_flash("success", f"Recorded verified label for {res['transaction_id']}.")
                                st.rerun()
                            except Exception as exc:
                                render_error_state("Feedback rejected", exc)

        with e_col:
            st.markdown("#### API Status Codes & Dispositions")
            sc_counts = err_tel.get("status_code_counts") or {}
            disp = mon.get("alert_review_outcomes") or {}
            tel_c1, tel_c2 = st.columns(2)
            with tel_c1:
                st.caption("HTTP Status Counts")
                if sc_counts:
                    st.dataframe(
                        pd.DataFrame([{"Status": k, "Requests": v} for k, v in sorted(sc_counts.items())]),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("No HTTP telemetry yet.")
            with tel_c2:
                st.caption("Alert Dispositions")
                disp_rows = [
                    {"Disposition": k.replace("_", " ").title(), "Count": v}
                    for k, v in disp.items()
                    if isinstance(v, (int, float))
                ]
                if disp_rows:
                    st.dataframe(pd.DataFrame(disp_rows), width="stretch", hide_index=True)
                else:
                    st.caption("No alert dispositions yet.")

            recent_errs = err_tel.get("recent_api_errors") or []
            if recent_errs:
                st.markdown("**Recent API Errors (4xx/5xx)**")
                st.dataframe(pd.DataFrame(recent_errs), width="stretch", hide_index=True)
            else:
                st.caption("No recent API errors recorded in this session.")

        st.divider()
        render_section_header(
            "Live Feature & Data Drift",
            "Population Stability Index (PSI) and two-sample KS statistics vs training reference baseline.",
            badge="DRIFT MONITOR",
        )
        drift = mon.get("data_and_feature_drift") or {}
        ev_meta = drift.get("evidently") or {}
        st.caption(
            f"Drift Engine: `{ev_meta.get('engine', 'scipy_psi_ks_fallback')}` · "
            f"PSI guide: `< 0.10` stable, `0.10–0.25` moderate shift, `>= 0.25` significant drift · "
            f"KS p-value `< 0.05` indicates distribution change."
        )
        st.write(f"**Drift Status:** `{drift.get('status')}` — {drift.get('message', '')}")
        c_drift = mon.get("concept_drift") or {}
        if c_drift:
            p_ph = c_drift.get("prediction_stream") or {}
            e_ph = c_drift.get("error_stream") or {}
            st.caption(
                f"**Concept Drift (Page-Hinkley):** Prediction stream `{p_ph.get('status', 'N/A')}` "
                f"(stat `{p_ph.get('max_statistic', 0)}`) · Error stream `{e_ph.get('status', 'N/A')}`"
            )
        try:
            integ = api.get_model_integrity()
            ig = integ.get("integrity") or {}
            sha = str(ig.get("actual_sha256") or "")[:16]
            st.caption(
                f"**Bundle Integrity:** `{ig.get('status', 'UNKNOWN')}` · "
                f"SHA-256: `{sha}...` · Shadow Challenger: `{integ.get('shadow_model_name') or 'None'}`"
            )
        except Exception:
            pass
        cat_feats = drift.get("categorical_features") or []
        if cat_feats:
            with st.expander("Categorical Feature Drift (PSI & TVD)"):
                st.dataframe(pd.DataFrame(cat_feats), width="stretch", hide_index=True)
        feats = drift.get("features", [])
        if feats:
            df_d = pd.DataFrame(feats)
            render_plotly_chart(build_drift_psi_chart(feats, palette))
            st.dataframe(
                df_d,
                width="stretch",
                hide_index=True,
                column_config={
                    "feature": st.column_config.TextColumn("Feature"),
                    "psi": st.column_config.ProgressColumn("PSI", min_value=0.0, max_value=1.0, format="%.4f"),
                    "ks_statistic": st.column_config.NumberColumn("KS Stat", format="%.4f"),
                    "ks_p_value": st.column_config.NumberColumn("KS p-value", format="%.5f"),
                    "ref_mean": st.column_config.NumberColumn("Ref Mean", format="%.4f"),
                    "live_mean": st.column_config.NumberColumn("Live Mean", format="%.4f"),
                    "status": st.column_config.TextColumn("Status"),
                },
            )
        else:
            render_empty_state(
                "Drift Diagnostics Pending Minimum Sample Size",
                drift.get("message", "More live transactions are required to compute feature drift."),
                "Score at least 15 transactions to compare live distributions against training reference statistics.",
            )

    if role in ("admin", "analyst"):
        st.divider()
        render_section_header(
            "Security & Decision Audit Logs",
            "Immutable trail of logins, scorings, human alert decisions, labels & model governance actions.",
        )
        with st.spinner("Loading audit trail..."):
            try:
                logs = api.get_audit_logs(limit=60)
                if logs.get("items"):
                    st.dataframe(pd.DataFrame(logs["items"]), width="stretch", hide_index=True)
                else:
                    render_empty_state("Audit Log Empty", "No audit trail events have been recorded yet.")
            except Exception as exc:
                render_error_state("Could not load audit logs", exc)
