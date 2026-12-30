"""SentinelAI Enterprise FinTech Fraud Security Dashboard Entrypoint."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st  # noqa: E402

from dashboard.api_client import SentinelAPIClient  # noqa: E402
from dashboard.components import lucide_icon, render_error_state, render_flash  # noqa: E402
from dashboard.pages.customer_behaviour import render_customer_behaviour_page  # noqa: E402
from dashboard.pages.fraud_alerts import render_fraud_alerts_page  # noqa: E402
from dashboard.pages.fraud_detection import render_fraud_detection_page  # noqa: E402
from dashboard.pages.overview import render_overview_page  # noqa: E402
from dashboard.pages.system_models import render_system_models_page  # noqa: E402
from dashboard.pages.transaction_history import render_transaction_history_page  # noqa: E402
from dashboard.styles import SENTINEL_LOGO_SVG, clean_html, inject_theme_css  # noqa: E402

st.set_page_config(
    page_title="SentinelAI — Fraud Security Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme" not in st.session_state:
    st.session_state["theme"] = "Dark"
if "auth_token" not in st.session_state:
    st.session_state["auth_token"] = None
    st.session_state["auth_user"] = None

api_url = os.getenv("API_BASE_URL", "http://localhost:8000")

NAV_SECTIONS = [
    "Overview",
    "Transaction Analysis",
    "Fraud Alerts",
    "Transactions",
    "Customers",
    "System & Models",
]

with st.sidebar:
    st.markdown(
        clean_html(
            f"""
            <div class="sx-brand">
            {SENTINEL_LOGO_SVG}
            <div>
            <div class="sx-brand-name">SentinelAI</div>
            <div class="sx-brand-sub">Fraud Security Console</div>
            </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    theme_choice = st.radio(
        "Theme",
        ["Dark", "Light"],
        index=0 if st.session_state["theme"] == "Dark" else 1,
        horizontal=True,
    )
    st.session_state["theme"] = theme_choice

palette = inject_theme_css(st.session_state["theme"])

with st.sidebar:
    st.divider()
    if st.session_state["auth_token"] is None:
        st.markdown("**Operator Sign-In**")
        with st.form("login_form"):
            email = st.text_input("Email", value="admin@sentinelai.dev")
            password = st.text_input("Password", type="password", value="SentinelAdmin!2026")
            submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
        if submitted:
            with st.spinner("Authenticating..."):
                try:
                    client = SentinelAPIClient(base_url=api_url)
                    res = client.login(email.strip(), password)
                    st.session_state["auth_token"] = res["access_token"]
                    st.session_state["auth_user"] = res["user"]
                    st.rerun()
                except Exception as exc:
                    render_error_state("Sign-in failed", exc)
        with st.expander("Demo Accounts & Roles"):
            st.caption(
                "**Admin** (full access): `admin@sentinelai.dev` / `SentinelAdmin!2026`\n\n"
                "**Analyst** (score & review alerts): `analyst@sentinelai.dev` / `SentinelAnalyst!2026`\n\n"
                "**Viewer** (read-only): `viewer@sentinelai.dev` / `SentinelViewer!2026`"
            )
    else:
        user = st.session_state["auth_user"]
        full_name = str(user.get("full_name", "Operator"))
        initials = "".join(part[0] for part in full_name.split()[:2]).upper() or "OP"
        role_text = html.escape(str(user.get("role", "viewer")).upper())
        st.markdown(
            clean_html(
                f"""
                <div class="sx-user-card">
                <div class="sx-avatar">{html.escape(initials)}</div>
                <div style="min-width:0;">
                <div class="sx-user-name">{html.escape(full_name)}</div>
                <div class="sx-user-email">{html.escape(str(user.get("email", "")))}</div>
                <span class="risk-badge risk-accent" style="margin-top:0.2rem;">{role_text}</span>
                </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", width="stretch"):
            st.session_state["auth_token"] = None
            st.session_state["auth_user"] = None
            st.rerun()

    st.divider()
    pending_nav = st.session_state.pop("_pending_nav", None)
    if pending_nav in NAV_SECTIONS:
        st.session_state["nav_section"] = pending_nav
    if "nav_section" not in st.session_state or st.session_state["nav_section"] not in NAV_SECTIONS:
        st.session_state["nav_section"] = NAV_SECTIONS[0]
    selected_page = st.radio("Navigation", NAV_SECTIONS, key="nav_section")

    st.divider()
    st.markdown(
        clean_html(
            f"""
            <div class="sx-sidebar-note">
            <div style="display:flex;align-items:center;gap:0.35rem;font-weight:600;margin-bottom:0.2rem;">
            {lucide_icon("lock", size=12, color=palette["medium"])} Simulation Mode
            </div>
            Simulated traffic only. Blocking &amp; model promotions require explicit human approval.
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

# Single live health probe shared between top bar and Overview (also detects wrong service on API_BASE_URL)
health_probe = None
backend_mismatch_msg: str | None = None
api_pill_html = '<span class="sx-pill"><span class="sx-dot sx-dot-medium"></span>Sign-In Required</span>'
role_pill_html = ""

try:
    probe_client = SentinelAPIClient(
        base_url=api_url, token=st.session_state["auth_token"]
    )
    candidate_health = probe_client.health()
    probe_app = candidate_health.get("app_name") or candidate_health.get("app")
    if probe_app and probe_app != "SentinelAI":
        backend_mismatch_msg = (
            f"`{api_url}` is responding as **{probe_app}**, not **SentinelAI**. "
            "Start SentinelAI on a free port (e.g., `8001`) and set `API_BASE_URL=http://127.0.0.1:8001`."
        )
        api_pill_html = '<span class="sx-pill"><span class="sx-dot sx-dot-high"></span>Wrong Backend Port</span>'
    else:
        health_probe = candidate_health
        if st.session_state["auth_token"] is not None:
            r_label = html.escape(str(st.session_state["auth_user"]["role"]).upper())
            role_pill_html = f'<span class="sx-pill">{r_label}</span>'
            if health_probe.get("status") == "healthy":
                rd_mode = (health_probe.get("redis") or {}).get("mode", "fallback")
                lbl = "API Healthy · Redis" if rd_mode == "redis" else "API Healthy · Local Cache"
                api_pill_html = (
                    f'<span class="sx-pill"><span class="sx-dot sx-dot-low"></span>{html.escape(lbl)}</span>'
                )
            else:
                api_pill_html = '<span class="sx-pill"><span class="sx-dot sx-dot-medium"></span>API Degraded</span>'
except Exception:
    if st.session_state["auth_token"] is not None:
        r_label = html.escape(str(st.session_state["auth_user"]["role"]).upper())
        role_pill_html = f'<span class="sx-pill">{r_label}</span>'
    api_pill_html = '<span class="sx-pill"><span class="sx-dot sx-dot-high"></span>API Unreachable</span>'

# Slim Stripe / Linear top utility header bar
st.markdown(
    clean_html(
        f"""
        <div class="sx-topbar">
        <div class="sx-topbar-left">
        {SENTINEL_LOGO_SVG}
        <span class="sx-topbar-crumb">SentinelAI</span>
        <span class="sx-topbar-sep">/</span>
        <span class="sx-topbar-meta">{html.escape(str(selected_page))}</span>
        </div>
        <div class="sx-pill-row">
        <span class="sx-pill sx-pill-sim"><span class="sx-dot sx-dot-medium"></span>Simulation Mode</span>
        {api_pill_html}
        {role_pill_html}
        <span class="sx-pill">{html.escape(str(st.session_state["theme"]))}</span>
        </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

if backend_mismatch_msg:
    st.warning(backend_mismatch_msg)

if st.session_state["auth_token"] is None:
    st.markdown(
        clean_html(
            f"""
            <div class="sx-login-panel">
            <span class="risk-badge risk-accent">ENTERPRISE FRAUD SECURITY</span>
            <h2 style="margin:0.65rem 0 0.35rem 0;font-size:1.55rem;font-weight:700;letter-spacing:-0.025em;">
            Financial Fraud Monitoring, Built for Operators
            </h2>
            <p style="max-width:680px;font-size:0.9rem;opacity:0.78;margin:0;line-height:1.5;">
            Triage flagged transactions, inspect calibrated risk scores alongside SHAP explanations,
            profile customer spending baselines, and manage ML model approvals with strict RBAC.
            </p>
            <div class="sx-pillar-grid">
            <div class="sx-pillar">
            {lucide_icon("shield-check", size=18, color=palette["accent"])}
            <div class="sx-pillar-title">Calibrated ML Scoring</div>
            <div class="sx-pillar-desc">Supervised &amp; anomaly ensemble separating fraud probability from composite risk index.</div>
            </div>
            <div class="sx-pillar">
            {lucide_icon("users", size=18, color=palette["accent"])}
            <div class="sx-pillar-title">Customer Baselines</div>
            <div class="sx-pillar-desc">Causal history profiling across spending, devices, locations, and velocity with cold-start safety.</div>
            </div>
            <div class="sx-pillar">
            {lucide_icon("sparkles", size=18, color=palette["accent"])}
            <div class="sx-pillar-title">Explainable Decisions</div>
            <div class="sx-pillar-desc">Global and local SHAP attributions grounded directly in the active classifier output.</div>
            </div>
            <div class="sx-pillar">
            {lucide_icon("lock", size=18, color=palette["accent"])}
            <div class="sx-pillar-title">Human-Gated Safety</div>
            <div class="sx-pillar-desc">Immutable audit logs, approval-gated simulated blocking, and MLflow rollback controls.</div>
            </div>
            </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    st.info(
        "Sign in using the sidebar form to open the SentinelAI fraud monitoring console."
    )
    st.stop()

api = SentinelAPIClient(base_url=api_url, token=st.session_state["auth_token"])
user_role = st.session_state["auth_user"]["role"]
render_flash()

if selected_page == "Overview":
    render_overview_page(api, palette, user_role, health_data=health_probe)
elif selected_page == "Transaction Analysis":
    render_fraud_detection_page(api, palette, user_role)
elif selected_page == "Fraud Alerts":
    render_fraud_alerts_page(api, palette, user_role)
elif selected_page == "Transactions":
    render_transaction_history_page(api, palette)
elif selected_page == "Customers":
    render_customer_behaviour_page(api, palette)
elif selected_page == "System & Models":
    render_system_models_page(api, palette, user_role)
