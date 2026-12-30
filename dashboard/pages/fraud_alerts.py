"""Section 3: Fraud Alerts Investigation Workspace (Search, Filters, Details Drawer, Decisions)."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from dashboard.api_client import SentinelAPIClient
from dashboard.components import (
    build_shap_local_chart,
    render_alert_banner,
    render_dual_score_panel,
    render_empty_state,
    render_error_state,
    render_plotly_chart,
    render_section_header,
    render_shap_factor_columns,
    render_simulation_notice,
    render_surface_card,
    render_tag_card,
    set_flash,
)
from dashboard.styles import clean_html, render_kpi_card, render_risk_badge, render_status_badge


def render_fraud_alerts_page(api: SentinelAPIClient, palette: dict[str, str], role: str) -> None:
    render_section_header(
        "Fraud Alerts",
        "Investigate flagged transactions with SHAP evidence, customer history, and human-gated decisions.",
        icon="alert-triangle",
    )
    render_simulation_notice(
        "Simulated blocking requires explicit human confirmation checkbox and writes only to SentinelAI's database."
    )

    with st.container(border=True):
        s_col, f1, f2, f3 = st.columns([1.4, 0.95, 0.9, 0.65])
        search_q = s_col.text_input(
            "Search Alerts",
            placeholder="Transaction ID, Customer ID, or reason...",
        )
        status_labels = {
            "All": "All Statuses",
            "open": "Open",
            "simulated_blocked": "Blocked (Simulated)",
            "approved_genuine": "Approved Genuine",
            "escalated": "Escalated",
            "dismissed": "Dismissed",
        }
        status_filter = f1.selectbox(
            "Alert Status",
            list(status_labels.keys()),
            format_func=lambda k: status_labels.get(k, k),
        )
        risk_filter = f2.selectbox("Risk Tier", ["All", "Medium Risk", "High Risk"])
        limit = int(f3.selectbox("Page Size", [25, 50, 100], index=1))

    filter_key = f"{status_filter}|{risk_filter}|{limit}"
    if st.session_state.get("alerts_filter_key") != filter_key:
        st.session_state["alerts_filter_key"] = filter_key
        st.session_state["alerts_offset"] = 0
    offset = int(st.session_state.get("alerts_offset", 0))

    query = search_q.strip().lower()
    fetch_limit = 500 if query else limit
    fetch_offset = 0 if query else offset

    with st.spinner("Loading fraud alerts queue..."):
        try:
            alerts_resp = api.list_alerts(
                status=status_filter, risk_category=risk_filter, limit=fetch_limit, offset=fetch_offset
            )
        except Exception as exc:
            render_error_state("Failed to load alerts", exc)
            return

    raw_items = alerts_resp.get("items", [])
    total = int(alerts_resp.get("total", len(raw_items)))

    if query:
        items = [
            a
            for a in raw_items
            if query in str(a.get("transaction_id", "")).lower()
            or query in str(a.get("customer_id", "")).lower()
            or query in str(a.get("explanation_summary", "")).lower()
        ]
    else:
        items = raw_items

    open_cnt = sum(1 for a in raw_items if a.get("status") == "open")
    blocked_cnt = sum(1 for a in raw_items if a.get("status") == "simulated_blocked")
    high_cnt = sum(1 for a in raw_items if a.get("risk_category") == "High Risk")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Matching Alerts", f"{total:,}", f"{len(items):,} shown", tone="accent", palette=palette)
    with k2:
        render_kpi_card("Open Queue", f"{open_cnt:,}", "Awaiting review", tone="medium", palette=palette)
    with k3:
        render_kpi_card("Simulated Blocked", f"{blocked_cnt:,}", "Human confirmed", tone="high", palette=palette)
    with k4:
        render_kpi_card("High Risk", f"{high_cnt:,}", "Score >= 70", tone="high", palette=palette)

    if not items:
        render_empty_state(
            "No Matching Alerts",
            "No fraud alerts match your search and filter criteria.",
            "Clear the search box or adjust status / risk tier filters.",
        )
        return

    # Master-Detail Investigation Layout: Queue (left) + Transaction Details Drawer (right)
    q_col, drawer_col = st.columns([1.15, 1.05])

    with q_col:
        nav_l, nav_c, nav_r = st.columns([1, 2, 1])
        with nav_l:
            if st.button("Prev", disabled=(offset <= 0), width="stretch", key="alert_prev"):
                st.session_state["alerts_offset"] = max(offset - limit, 0)
                st.rerun()
        with nav_c:
            start_idx = offset + 1 if raw_items else 0
            end_idx = offset + len(raw_items)
            st.markdown(
                f"<div style='text-align:center;font-size:0.78rem;opacity:0.72;padding-top:0.42rem;'>"
                f"Alerts <b>{start_idx}–{end_idx}</b> of <b>{total:,}</b></div>",
                unsafe_allow_html=True,
            )
        with nav_r:
            if st.button("Next", disabled=(offset + len(raw_items) >= total), width="stretch", key="alert_next"):
                st.session_state["alerts_offset"] = offset + limit
                st.rerun()

        df = pd.DataFrame(items)
        display_cols = [
            c
            for c in (
                "id",
                "transaction_id",
                "customer_id",
                "amount",
                "risk_score",
                "risk_category",
                "status",
                "created_at",
            )
            if c in df.columns
        ]
        st.dataframe(
            df[display_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("#", format="%d"),
                "transaction_id": st.column_config.TextColumn("Transaction ID"),
                "customer_id": st.column_config.TextColumn("Customer"),
                "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
                "risk_category": st.column_config.TextColumn("Tier"),
                "status": st.column_config.TextColumn("Status"),
                "created_at": st.column_config.DatetimeColumn("Created (UTC)", format="YYYY-MM-DD HH:mm"),
            },
        )

    with drawer_col:
        with st.container(border=True):
            alert_ids = [item["id"] for item in items]
            selected_id = st.selectbox(
                "Investigation Drawer — Select Alert",
                alert_ids,
                format_func=lambda aid: (
                    f"Alert #{aid} · "
                    f"{next(x['transaction_id'] for x in items if x['id'] == aid)} "
                    f"({next(x['risk_category'] for x in items if x['id'] == aid)})"
                ),
            )
            selected_alert = next(a for a in items if a["id"] == selected_id)
            st.markdown(
                clean_html(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.55rem;">
                    <div>
                    <div style="font-size:0.98rem;font-weight:700;">{html.escape(str(selected_alert['transaction_id']))}</div>
                    <div style="font-size:0.78rem;opacity:0.72;">Customer: {html.escape(str(selected_alert['customer_id']))} · ${float(selected_alert.get('amount') or 0):,.2f}</div>
                    </div>
                    <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                    {render_risk_badge(str(selected_alert['risk_category']))}
                    {render_status_badge(str(selected_alert.get('status', 'open')))}
                    </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            tab_tx, tab_shap, tab_cust, tab_net, tab_dec = st.tabs(
                ["Details", "SHAP", "Customer History", "Network & Assistant", "Decision"]
            )

            tx_detail = None
            try:
                tx_detail = api.get_transaction(str(selected_alert["transaction_id"]))
            except Exception:
                tx_detail = None

            with tab_tx:
                if tx_detail:
                    render_dual_score_panel(
                        fraud_probability=float(tx_detail["fraud_probability"]),
                        risk_score=int(tx_detail["risk_score"]),
                        is_calibrated=bool(tx_detail.get("is_probability_calibrated", False)),
                        calibration_method=tx_detail.get("calibration_method"),
                    )
                    render_surface_card(
                        "Transaction Metadata",
                        [
                            ("Merchant", str(tx_detail.get("merchant_id") or "N/A")),
                            ("Payment Rail", str(tx_detail.get("payment_method") or "N/A")),
                            ("Device", str(tx_detail.get("device_info") or "N/A")),
                            ("Location", str(tx_detail.get("location") or "N/A")),
                            ("IP Address", str(tx_detail.get("ip_address") or "N/A")),
                            ("Status", str(tx_detail.get("status") or "N/A")),
                        ],
                    )
                else:
                    st.write(str(selected_alert.get("explanation_summary") or ""))

                if selected_alert.get("risk_factors"):
                    render_tag_card(
                        "Risk Factors",
                        [str(f) for f in selected_alert["risk_factors"]],
                    )

            with tab_shap:
                if tx_detail and tx_detail.get("shap_explanation"):
                    shap_exp = tx_detail["shap_explanation"]
                    st.info(shap_exp.get("explanation_summary", ""))
                    render_plotly_chart(
                        build_shap_local_chart(shap_exp.get("all_contributions", []), palette, top_n=8)
                    )
                    render_shap_factor_columns(shap_exp)
                else:
                    st.caption("Detailed SHAP attributions unavailable for this alert.")

            with tab_cust:
                try:
                    profile = api.get_customer_behavior(str(selected_alert["customer_id"]))
                    if not profile.get("behavioural_analysis_available"):
                        render_empty_state(
                            "Insufficient History",
                            profile.get("message", "No historical baseline exists for this customer."),
                        )
                    else:
                        render_surface_card(
                            f"Baseline — {selected_alert['customer_id']}",
                            [
                                ("Historical Txns", f"{profile.get('tx_count', 0):,}"),
                                ("Avg Spend", f"${float(profile.get('avg_amount') or 0):,.2f}"),
                                ("Max Spend", f"${float(profile.get('max_amount') or 0):,.2f}"),
                                ("Common Devices", ", ".join(profile.get("common_devices", [])[:3]) or "N/A"),
                                ("Common Locations", ", ".join(profile.get("common_locations", [])[:3]) or "N/A"),
                            ],
                        )
                        rec_tx = profile.get("recent_transactions") or []
                        if rec_tx:
                            st.dataframe(
                                pd.DataFrame(rec_tx[:5])[["transaction_id", "amount", "risk_score", "risk_category"]],
                                width="stretch",
                                hide_index=True,
                            )
                except Exception as exc:
                    render_error_state("Could not load customer history", exc)

            with tab_net:
                st.caption("Advisory entity graph (connected accounts are NOT automatically labeled as fraud).")
                try:
                    g_rep = api.get_customer_graph(
                        str(selected_alert["customer_id"]),
                        exclude_transaction_id=str(selected_alert["transaction_id"]),
                    )
                    st.markdown(
                        f"**Graph Risk Score:** `{g_rep.get('graph_risk_score', 0)}/100` · "
                        f"**Component Size:** `{g_rep.get('connected_component_size', 0)}` · "
                        f"**Shared Devices:** `{len(g_rep.get('shared_device_customers', []))}` · "
                        f"**Shared IPs:** `{len(g_rep.get('shared_ip_customers', []))}`"
                    )
                    for ind in g_rep.get("indicators", []):
                        st.write(f"- {ind}")
                    ego = g_rep.get("ego_subgraph") or {}
                    e_nodes = ego.get("nodes") or []
                    e_edges = ego.get("edges") or []
                    if e_nodes:
                        import plotly.graph_objects as go

                        node_map = {n["id"]: n for n in e_nodes}
                        ex, ey = [], []
                        for ed in e_edges:
                            s, t = node_map.get(ed["source"]), node_map.get(ed["target"])
                            if s and t:
                                ex.extend([s["x"], t["x"], None])
                                ey.extend([s["y"], t["y"], None])
                        color_map = {
                            "customer": palette["accent"],
                            "device": "#F59E0B",
                            "ip": "#EF4444",
                            "merchant": "#10B981",
                            "payment": "#94A3B8",
                        }
                        fig_g = go.Figure()
                        fig_g.add_trace(
                            go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=1, color="rgba(148,163,184,0.45)"), hoverinfo="none")
                        )
                        fig_g.add_trace(
                            go.Scatter(
                                x=[n["x"] for n in e_nodes],
                                y=[n["y"] for n in e_nodes],
                                mode="markers+text",
                                text=[n["label"][:14] for n in e_nodes],
                                textposition="top center",
                                marker=dict(
                                    size=[16 if n.get("is_target") else 10 for n in e_nodes],
                                    color=[color_map.get(n["entity_type"], palette["muted"]) for n in e_nodes],
                                ),
                                hovertext=[
                                    f"{n['entity_type']}: {n['label']} (tx={n['tx_count']}, flagged={n['flagged_tx_count']})"
                                    for n in e_nodes
                                ],
                                hoverinfo="text",
                            )
                        )
                        fig_g.update_layout(
                            height=250,
                            margin=dict(l=8, r=8, t=8, b=8),
                            showlegend=False,
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            xaxis=dict(visible=False),
                            yaxis=dict(visible=False),
                        )
                        render_plotly_chart(fig_g)
                except Exception as exc:
                    render_error_state("Could not load entity graph", exc)

                if role in ("admin", "analyst"):
                    st.divider()
                    if st.button("Generate Investigation Brief", key=f"inv_brief_{selected_alert['transaction_id']}"):
                        with st.spinner("Assembling cited evidence & policy SOPs..."):
                            try:
                                brief = api.investigate_transaction(str(selected_alert["transaction_id"]))
                                st.session_state[f"brief_{selected_alert['transaction_id']}"] = brief
                            except Exception as exc:
                                render_error_state("Investigation assistant failed", exc)
                    saved_brief = st.session_state.get(f"brief_{selected_alert['transaction_id']}")
                    if saved_brief:
                        st.markdown(saved_brief.get("summary_markdown", ""))
                        if saved_brief.get("matched_policies"):
                            with st.expander("Matched Policy SOP Citations"):
                                for pol in saved_brief["matched_policies"]:
                                    st.markdown(f"**{pol['title']}** (`{pol['source_file']}`, score `{pol['relevance_score']}`)")
                                    st.caption(pol["excerpt"])

            with tab_dec:
                if role not in ("admin", "analyst"):
                    render_alert_banner(
                        "medium",
                        "Read-Only Role",
                        "Viewer role cannot record alert dispositions. Sign in as Analyst or Admin.",
                    )
                else:
                    decision_labels = {
                        "approved_genuine": "Approve as Genuine",
                        "simulated_blocked": "Block Transaction (Simulated)",
                        "escalated": "Escalate for Investigation",
                        "dismissed": "Dismiss Alert",
                    }
                    with st.form("alert_decision_form"):
                        decision = st.selectbox(
                            "Decision",
                            list(decision_labels.keys()),
                            format_func=lambda k: decision_labels.get(k, k),
                        )
                        confirm = st.checkbox(
                            "I confirm explicit human review (mandatory for Block Transaction)"
                        )
                        st.caption(
                            "Blocking updates SentinelAI's simulation status only — no live payment network call is made."
                        )
                        notes = st.text_area(
                            "Investigation Notes",
                            placeholder="Document review findings...",
                            height=85,
                        )
                        submit = st.form_submit_button("Submit Decision", type="primary")
                    if submit:
                        with st.spinner("Recording decision & audit trail..."):
                            try:
                                out = api.decide_alert(
                                    alert_id=int(selected_id),
                                    decision=decision,
                                    confirm_human_approval=confirm,
                                    notes=notes,
                                )
                                set_flash("success", str(out["simulated_action_note"]))
                                st.rerun()
                            except Exception as exc:
                                render_error_state("Decision rejected", exc)
