"""Section 6: System & Models (4 Tabs: Performance, Explainable AI, Monitoring, Governance)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_confusion_matrix_chart,
    build_mlflow_comparison_chart,
    build_pr_curves_chart,
    build_precision_recall_comparison_chart,
    build_roc_curves_chart,
    render_champion_spotlight,
    render_empty_state,
    render_error_state,
    render_plotly_chart,
    render_section_header,
    set_flash,
)
from dashboard.pages.explainable_ai import render_explainable_ai_page
from dashboard.pages.system_health import render_system_health_page


def _render_performance_tab(perf: dict, palette: dict[str, str]) -> None:
    active_model = perf.get("active_model")
    if active_model:
        render_champion_spotlight(active_model)

    ds_meta = perf.get("dataset_metadata", {})
    if ds_meta:
        badge = "SYNTHETIC DEMO DATASET" if ds_meta.get("is_synthetic") else "PUBLIC / PRODUCTION DATASET"
        raw_splits = ds_meta.get("split_sizes")
        if isinstance(raw_splits, dict):
            splits_str = " · ".join(f"{str(k).title()} {int(v):,}" for k, v in raw_splits.items())
        else:
            splits_str = str(raw_splits)
        st.info(
            f"**Training Dataset:** `{ds_meta.get('dataset_name')}` ({badge}) · "
            f"**Splits:** {splits_str} · {ds_meta.get('notes', '')}"
        )

    models = perf.get("models", [])
    if not models:
        render_empty_state(
            "No Evaluated Models Synced",
            "No trained and evaluated model records were found in the backend registry.",
            "Run `python -m ml.training.train_pipeline` and restart the API to sync metrics.",
        )
        return

    table_rows = []
    for m in models:
        tm = m.get("test_metrics") or {}
        table_rows.append(
            {
                "ID": m["id"],
                "Model": m["model_name"],
                "Version": m.get("model_version"),
                "Family": m["model_family"],
                "Strategy": m["imbalance_strategy"],
                "PR-AUC": tm.get("pr_auc"),
                "ROC-AUC": tm.get("roc_auc"),
                "F1": tm.get("f1_score"),
                "Precision": tm.get("precision"),
                "Recall": tm.get("recall"),
                "FPR": tm.get("false_positive_rate"),
                "Brier": tm.get("brier_score"),
                "ECE": tm.get("ece"),
                "Calibrated": bool(m["is_calibrated"]),
                "Status": m["approval_status"],
            }
        )
    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.5f"),
            "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.5f"),
            "F1": st.column_config.NumberColumn("F1", format="%.4f"),
            "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
            "FPR": st.column_config.NumberColumn("FPR", format="%.5f"),
            "Brier": st.column_config.NumberColumn("Brier", format="%.5f"),
            "ECE": st.column_config.NumberColumn("ECE", format="%.5f"),
            "Calibrated": st.column_config.CheckboxColumn("Cal."),
        },
    )

    with st.container(border=True):
        render_plotly_chart(build_precision_recall_comparison_chart(models, palette))

    c_pr, c_roc = st.columns(2)
    with c_pr:
        with st.container(border=True):
            render_plotly_chart(build_pr_curves_chart(models, palette))
    with c_roc:
        with st.container(border=True):
            render_plotly_chart(build_roc_curves_chart(models, palette))

    selected_idx = st.selectbox(
        "Inspect Confusion Matrix",
        list(range(len(models))),
        format_func=lambda i: (
            f"{models[i]['model_name']} ({models[i].get('model_version', '')}) "
            f"[{models[i]['approval_status']}]"
        ),
    )
    sel_m = models[selected_idx]
    cm = (sel_m.get("test_metrics") or {}).get("confusion_matrix", {})
    if cm:
        with st.container(border=True):
            render_plotly_chart(
                build_confusion_matrix_chart(cm, palette, f"Confusion Matrix — {sel_m['model_name']}")
            )
    else:
        render_empty_state("No Confusion Matrix", f"No confusion matrix stored for {sel_m['model_name']}.")

    smote_bench = perf.get("smote_cv_benchmark", {})
    if smote_bench:
        with st.expander("SMOTE Cross-Validation Benchmark"):
            st.json(smote_bench)

    eda = perf.get("eda_summary", {})
    if eda:
        with st.expander("Training Dataset EDA Summary"):
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Total Rows", f"{eda.get('total_rows', 0):,}")
            e2.metric("Fraud Samples", f"{eda.get('fraud_count', 0):,}")
            e3.metric("Fraud Rate", f"{eda.get('fraud_rate', 0.0) * 100:.2f}%")
            e4.metric("Imbalance Ratio", f"{eda.get('imbalance_ratio', 0)}:1")
            if eda.get("amount_statistics"):
                st.json(eda["amount_statistics"])
            if eda.get("payment_method_breakdown"):
                st.dataframe(pd.DataFrame(eda["payment_method_breakdown"]), width="stretch", hide_index=True)

    with st.expander("Plain-English Metric Guide"):
        st.caption(
            "**PR-AUC** — Overall fraud ranking quality under class imbalance (higher is better, primary selection metric).\n\n"
            "**ROC-AUC** — Ranking separation between fraud and genuine across thresholds.\n\n"
            "**Precision / Recall** — Precision: % of flagged alerts that were truly fraud. Recall: % of real fraud caught.\n\n"
            "**FPR** — False Positive Rate (% of genuine transactions mistakenly flagged; lower is better).\n\n"
            "**Brier / ECE** — Probability calibration error (lower means predicted % matches real-world frequency)."
        )


def _format_model_option(m: dict) -> str:
    tm = m.get("test_metrics") or {}
    pr = tm.get("pr_auc")
    f1 = tm.get("f1_score")
    metrics_str = (
        f"PR-AUC {float(pr):.3f} · F1 {float(f1):.3f}"
        if isinstance(pr, (int, float)) and isinstance(f1, (int, float))
        else "metrics N/A"
    )
    return f"{m['model_name']} ({m.get('model_version', '')}) — {metrics_str} [{m['approval_status']}]"


def _render_governance_tab(
    api: SentinelAPIClient, perf: dict, palette: dict[str, str], role: str
) -> None:
    models = sorted(
        perf.get("models", []),
        key=lambda m: float((m.get("test_metrics") or {}).get("pr_auc") or 0.0),
        reverse=True,
    )
    active_model = perf.get("active_model")
    if active_model:
        render_champion_spotlight(active_model)

    col_left, col_right = st.columns([1.05, 1])

    with col_left:
        st.markdown("##### Human-Gated Approval & Promotion")
        st.caption(
            "Models are sorted highest PR-AUC first and never auto-deploy silently. Explicit Admin sign-off is required."
        )
        if not models:
            render_empty_state(
                "No Models Available for Governance",
                "Train and sync model versions before submitting approvals or promotions.",
            )
        else:
            model_by_id = {m["id"]: m for m in models}
            if role in ("admin", "analyst"):
                sub_candidates = [
                    m for m in models if m.get("approval_status") in ("evaluated", "rolled_back")
                ]
                if sub_candidates:
                    with st.form("submit_approval_form"):
                        sub_id = st.selectbox(
                            "Stage Candidate for Approval",
                            [m["id"] for m in sub_candidates],
                            format_func=lambda mid: _format_model_option(model_by_id[mid]),
                        )
                        sub_notes = st.text_input("Review Request Notes", key="sub_app_notes")
                        if st.form_submit_button("Submit Candidate for Approval"):
                            with st.spinner("Submitting candidate..."):
                                try:
                                    out = api.submit_model_for_approval(int(sub_id), notes=sub_notes)
                                    set_flash("success", f"Model {out['model_name']} queued as pending_approval.")
                                    st.rerun()
                                except Exception as exc:
                                    render_error_state("Submission rejected", exc)

            if role == "admin":
                with st.form("promote_model_form"):
                    target_id = st.selectbox(
                        "Promote Model to Active",
                        [m["id"] for m in models],
                        format_func=lambda mid: _format_model_option(model_by_id[mid]),
                    )
                    confirm = st.checkbox("Confirm validation metrics passed & approve promotion")
                    notes = st.text_input("Governance Sign-off Notes")
                    if st.form_submit_button("Approve & Promote Model", type="primary"):
                        with st.spinner("Promoting model & syncing MLflow aliases..."):
                            try:
                                res = api.promote_model(int(target_id), confirm=confirm, notes=notes)
                                set_flash(
                                    "success",
                                    f"Model {res['model_name']} ({res['model_version']}) promoted by {res['approved_by']}.",
                                )
                                st.rerun()
                            except Exception as exc:
                                render_error_state("Promotion blocked", exc)

                rollback_candidates = [
                    m for m in models if m.get("approval_status") != "approved_active"
                ]
                if rollback_candidates:
                    with st.form("rollback_model_form"):
                        rb_id = st.selectbox(
                            "Rollback Target Version",
                            [m["id"] for m in rollback_candidates],
                            format_func=lambda mid: _format_model_option(model_by_id[mid]),
                        )
                        rb_reason = st.text_input(
                            "Rollback Reason (required)",
                            placeholder="e.g., Elevated live FPR or drifted feature distribution",
                        )
                        rb_confirm = st.checkbox("Confirm human-approved rollback")
                        if st.form_submit_button("Execute Safe Rollback"):
                            with st.spinner("Executing rollback & syncing MLflow..."):
                                try:
                                    rb = api.rollback_model(
                                        int(rb_id), confirm=rb_confirm, reason=rb_reason
                                    )
                                    set_flash(
                                        "success",
                                        f"Rolled back to {rb['model_name']} ({rb['model_version']}) by {rb['approved_by']}.",
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    render_error_state("Rollback blocked", exc)
            else:
                st.info("Admin role required to approve promotions or execute rollbacks.")

    with col_right:
        st.markdown("##### MLflow Registry & Tracked Runs")
        with st.spinner("Querying MLflow tracking store..."):
            try:
                mlflow_runs = api.get_mlflow_runs(limit=25)
                mlflow_reg = api.get_mlflow_registry()
            except Exception as exc:
                render_error_state("Could not query MLflow service", exc)
                mlflow_runs, mlflow_reg = None, None

        if mlflow_reg and mlflow_reg.get("versions"):
            st.caption(f"Registered Model: `{mlflow_reg.get('registered_model_name')}`")
            ver_rows = [
                {
                    "Version": v["version"],
                    "Aliases": ", ".join(v.get("aliases", [])) or "none",
                    "Run ID": (v.get("run_id") or "")[:10],
                    "Approval": (v.get("tags") or {}).get("approval_status", "untagged"),
                    "Status": v["status"],
                }
                for v in mlflow_reg["versions"]
            ]
            st.dataframe(pd.DataFrame(ver_rows), width="stretch", hide_index=True)
        else:
            st.caption("No registered model versions found yet.")

        if mlflow_runs and mlflow_runs.get("runs"):
            with st.container(border=True):
                render_plotly_chart(build_mlflow_comparison_chart(mlflow_runs["runs"], palette))
            run_rows = [
                {
                    "Run ID": r["run_id"][:10],
                    "Run Name": r["run_name"],
                    "Status": r["status"],
                    "PR-AUC": (r.get("metrics") or {}).get("calibrated_test_pr_auc")
                    or (r.get("metrics") or {}).get("test_pr_auc"),
                    "F1": (r.get("metrics") or {}).get("calibrated_test_f1")
                    or (r.get("metrics") or {}).get("test_f1"),
                }
                for r in mlflow_runs["runs"]
            ]
            st.dataframe(pd.DataFrame(run_rows), width="stretch", hide_index=True)
        else:
            st.caption("No MLflow experiment runs available.")


def render_system_models_page(api: SentinelAPIClient, palette: dict[str, str], role: str) -> None:
    render_section_header(
        "System & Models",
        "Model benchmarks, SHAP explainability, production monitoring, drift diagnostics, and MLflow governance.",
        icon="cpu",
    )

    tab_perf, tab_xai, tab_mon, tab_gov = st.tabs(
        ["Model Performance", "Explainable AI", "Monitoring", "Model Governance"]
    )

    perf_data: dict | None = None
    perf_error: Exception | None = None
    with st.spinner("Loading model performance metadata..."):
        try:
            perf_data = api.get_models_performance()
        except Exception as exc:
            perf_error = exc

    with tab_perf:
        if perf_error is not None or perf_data is None:
            render_error_state("Failed to load model metrics", perf_error or "Unknown error")
        else:
            _render_performance_tab(perf_data, palette)

    with tab_xai:
        render_explainable_ai_page(api, palette)

    with tab_mon:
        render_system_health_page(api, palette, role)

    with tab_gov:
        if perf_error is not None or perf_data is None:
            render_error_state("Failed to load model registry metadata", perf_error or "Unknown error")
        else:
            _render_governance_tab(api, perf_data, palette, role)
