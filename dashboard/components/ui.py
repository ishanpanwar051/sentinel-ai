"""Reusable SentinelAI enterprise UI widgets, states, and layout components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from dashboard.components.icons import lucide_icon
from dashboard.styles import clean_html, render_risk_badge, render_status_badge

_HTTP_STATUS_HINTS: dict[int, str] = {
    401: "Session expired or invalid. Sign out and sign back in from the sidebar.",
    403: "Your active role does not allow this action. Switch to Analyst or Admin.",
    404: "The requested record was not found.",
    409: "Duplicate record ID rejected. Use a unique transaction ID and retry.",
    422: "Verify input bounds (amount > 0, valid IP/email, unique batch IDs, password <= 72 bytes).",
    429: "Rate limit exceeded. Wait a few seconds before retrying.",
    503: "Check System & Models -> Monitoring: the ML bundle or database may be unavailable.",
}


def render_section_header(
    title: str,
    subtitle: str | None = None,
    badge: str | None = None,
    icon: str | None = None,
) -> None:
    icon_html = lucide_icon(icon, size=18, color="#2563EB") if icon else ""
    badge_html = (
        f'<span class="risk-badge risk-accent">{html.escape(badge)}</span>' if badge else ""
    )
    sub_html = (
        f'<div class="sx-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    )
    st.markdown(
        clean_html(
            f"""
            <div class="sx-section">
            <div>
            <div class="sx-section-title">{icon_html}{html.escape(title)} {badge_html}</div>
            {sub_html}
            </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_simulation_notice(message: str | None = None) -> None:
    text = message or (
        "Simulation Mode Active — All records use synthetic demo traffic; no live banking "
        "connections exist and blocking requires explicit human approval."
    )
    st.markdown(
        clean_html(
            f"""
            <div class="sx-sim-bar">
            {lucide_icon("shield-alert", size=15, color="#F59E0B")}
            <span><strong>Simulation Environment:</strong> {html.escape(text)}</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, hint: str | None = None) -> None:
    hint_html = (
        f'<div class="sentinel-empty-hint">{html.escape(hint)}</div>' if hint else ""
    )
    st.markdown(
        clean_html(
            f"""
            <div class="sentinel-empty-card">
            <div class="sentinel-empty-title">{html.escape(title)}</div>
            <div class="sentinel-empty-msg">{html.escape(message)}</div>
            {hint_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_error_state(context: str, exc: Exception | str, hint: str | None = None) -> None:
    """Display consistent operator error alerts with HTTP status remediation hints."""
    st.error(f"**{context}:** {exc}")
    effective_hint = hint
    if effective_hint is None and not isinstance(exc, str):
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            effective_hint = _HTTP_STATUS_HINTS.get(status_code)
        elif status_code is None and "unreachable" in str(exc).lower():
            effective_hint = "Verify the FastAPI backend is running and `API_BASE_URL` matches."
    if effective_hint:
        st.caption(effective_hint)


def render_alert_banner(severity: str, title: str, detail: str) -> None:
    cls = "sentinel-alert-high" if severity == "high" else "sentinel-alert-medium"
    badge_cls = "risk-high" if severity == "high" else "risk-medium"
    badge_txt = "HIGH" if severity == "high" else "WARN"
    st.markdown(
        clean_html(
            f"""
            <div class="sentinel-alert-row {cls}">
            <span class="risk-badge {badge_cls}" style="flex-shrink:0;margin-top:0.08rem;">{badge_txt}</span>
            <div>
            <div class="sentinel-alert-title">{html.escape(str(title))}</div>
            <div class="sentinel-alert-detail">{html.escape(str(detail))}</div>
            </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_surface_card(
    title: str, rows: list[tuple[str, str]], icon: str | None = None
) -> None:
    icon_html = lucide_icon(icon, size=14) if icon else ""
    body = "".join(
        f'<div class="sentinel-surface-row">'
        f'<span class="sentinel-surface-key">{html.escape(str(k))}</span>'
        f'<span class="sentinel-surface-val">{html.escape(str(v))}</span>'
        f"</div>"
        for k, v in rows
    )
    st.markdown(
        f'<div class="sentinel-surface"><div class="sentinel-surface-title">{icon_html}{html.escape(title)}</div>{body}</div>',
        unsafe_allow_html=True,
    )


def render_tag_card(
    title: str,
    items: list[str],
    empty_text: str = "None recorded",
    icon: str | None = None,
) -> None:
    icon_html = lucide_icon(icon, size=14) if icon else ""
    if items:
        chips = "".join(
            f'<span class="sentinel-tag-chip">{html.escape(str(x))}</span>' for x in items
        )
    else:
        chips = f'<div style="font-size:0.80rem;opacity:0.7;">{html.escape(empty_text)}</div>'
    st.markdown(
        f'<div class="sentinel-surface"><div class="sentinel-surface-title">{icon_html}{html.escape(title)}</div>{chips}</div>',
        unsafe_allow_html=True,
    )


def render_health_strip(health: dict[str, Any]) -> None:
    """Compact 4-cell infrastructure health strip for Overview."""
    db = health.get("database") or {}
    rd = health.get("redis") or {}
    ml = health.get("ml_engine") or {}
    mf = health.get("mlflow") or {}
    cells = [
        ("Database", "Connected" if db.get("connected") else "Down", "low" if db.get("connected") else "high"),
        ("Cache", "Redis" if rd.get("connected") else "Local Fallback", "low" if rd.get("connected") else "medium"),
        ("ML Engine", "Ready" if ml.get("loaded") else "Unloaded", "low" if ml.get("loaded") else "high"),
        ("MLflow", "Ready" if mf.get("store_ready") else "Pending", "low" if mf.get("store_ready") else "medium"),
    ]
    inner = "".join(
        f'<div class="sx-health-cell">'
        f'<span class="sx-health-k">{html.escape(k)}</span>'
        f'<span class="sx-health-v"><span class="sx-dot sx-dot-{tone}"></span>{html.escape(v)}</span>'
        f"</div>"
        for k, v, tone in cells
    )
    st.markdown(f'<div class="sx-health-grid">{inner}</div>', unsafe_allow_html=True)


def render_recent_alerts_feed(alerts: list[dict[str, Any]]) -> None:
    """Render compact Stripe-style list rows for recent fraud alerts."""
    if not alerts:
        render_empty_state(
            "No Recent Alerts",
            "No Medium or High Risk fraud alerts are currently queued.",
            "Score transactions from Transaction Analysis or Overview Live Stream.",
        )
        return
    rows = []
    for a in alerts[:6]:
        tx_id = html.escape(str(a.get("transaction_id", "")))
        cid = html.escape(str(a.get("customer_id", "")))
        amt = float(a.get("amount") or 0.0)
        score = int(a.get("risk_score") or 0)
        tier = str(a.get("risk_category", "Medium Risk"))
        status = str(a.get("status", "open"))
        rows.append(
            f'<div class="sx-list-row">'
            f'<div style="min-width:0;">'
            f'<div class="sx-list-primary">{tx_id} · ${amt:,.2f}</div>'
            f'<div class="sx-list-secondary">{cid} · Risk Score {score}/100</div>'
            f"</div>"
            f'<div style="display:flex;gap:0.35rem;flex-wrap:wrap;justify-content:flex-end;">'
            f"{render_risk_badge(tier)}{render_status_badge(status)}"
            f"</div></div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_dual_score_panel(
    fraud_probability: float,
    risk_score: int,
    is_calibrated: bool,
    calibration_method: str | None = None,
) -> None:
    """Explicitly separate calibrated fraud probability from 0-100 composite risk score."""
    cal_label = (
        f"Calibrated ({calibration_method})" if is_calibrated and calibration_method else ("Calibrated" if is_calibrated else "Uncalibrated")
    )
    st.markdown(
        clean_html(
            f"""
            <div class="sx-dual-score">
            <div class="sx-dual-box">
            <div class="sx-dual-label">Fraud Probability · {html.escape(cal_label)}</div>
            <div class="sx-dual-num">{fraud_probability:.2%}</div>
            <div class="sx-dual-note">Model-estimated likelihood of fraud from supervised classifier.</div>
            </div>
            <div class="sx-dual-box">
            <div class="sx-dual-label">Composite Risk Score (0–100)</div>
            <div class="sx-dual-num">{int(risk_score)} / 100</div>
            <div class="sx-dual-note">Operational index blending ML, anomaly &amp; history. Not a probability.</div>
            </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_top_indicators(res: dict[str, Any]) -> None:
    """Show the top 3 concrete risk indicators sourced strictly from model/behaviour outputs."""
    cards: list[tuple[str, str, str]] = []
    beh = res.get("behavioural_analysis") or {}
    for name, info in (beh.get("risk_indicators") or {}).items():
        if isinstance(info, dict) and info.get("triggered"):
            sev = str(info.get("severity", "medium")).lower()
            cards.append(
                (sev, name.replace("_", " ").title(), str(info.get("reason") or "Triggered"))
            )
    shap_pos = (res.get("shap_explanation") or {}).get("positive_contributions") or []
    for item in shap_pos:
        if len(cards) >= 3:
            break
        label = str(item.get("label", item.get("feature", "")))
        if not any(label.lower() in c[1].lower() for c in cards):
            val = float(item.get("shap_value", 0.0))
            cards.append(
                ("high" if val >= 0.08 else "medium", label, f"SHAP contribution +{val:.4f} toward higher risk")
            )
    if not cards:
        for rf in (res.get("risk_factors") or [])[:3]:
            cards.append(("low", "Model Signal", str(rf)))

    if not cards:
        cards.append(
            ("low", "No Elevated Risk Indicators", "Transaction signals stayed within expected baseline ranges.")
        )

    inner = []
    for sev, title, desc in cards[:3]:
        b_cls = "risk-high" if sev == "high" else ("risk-medium" if sev == "medium" else "risk-low")
        b_txt = "HIGH" if sev == "high" else ("MEDIUM" if sev == "medium" else "LOW")
        inner.append(
            f'<div class="sx-ind-card">'
            f'<span class="risk-badge {b_cls}">{b_txt}</span>'
            f'<div class="sx-ind-title">{html.escape(title)}</div>'
            f'<div class="sx-ind-desc">{html.escape(desc)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="sx-ind-grid">{"".join(inner)}</div>', unsafe_allow_html=True)


def render_champion_spotlight(model: dict[str, Any]) -> None:
    tm = model.get("test_metrics") or {}

    def _fmt(v: Any, digits: int = 4) -> str:
        return f"{float(v):.{digits}f}" if isinstance(v, (int, float)) else "N/A"

    def _pct(v: Any) -> str:
        return f"{float(v) * 100:.2f}%" if isinstance(v, (int, float)) else "N/A"

    chips = [
        ("PR-AUC", _fmt(tm.get("pr_auc"), 5)),
        ("ROC-AUC", _fmt(tm.get("roc_auc"), 5)),
        ("F1 Score", _fmt(tm.get("f1_score"), 4)),
        ("Precision", _pct(tm.get("precision"))),
        ("Recall", _pct(tm.get("recall"))),
        ("FPR", _pct(tm.get("false_positive_rate"))),
        ("Brier", _fmt(tm.get("brier_score"), 5)),
        ("ECE", _fmt(tm.get("ece"), 5)),
        ("Threshold", _fmt(model.get("decision_threshold"), 4)),
    ]
    chip_html = "".join(
        f'<div class="sentinel-stat-chip"><div class="sentinel-stat-chip-k">{k}</div>'
        f'<div class="sentinel-stat-chip-v">{v}</div></div>'
        for k, v in chips
    )
    name = html.escape(str(model.get("model_name", "Unknown")))
    ver = html.escape(str(model.get("model_version", "")))
    cal = html.escape(str(model.get("calibration_method") or "uncalibrated"))
    strat = html.escape(str(model.get("imbalance_strategy") or "standard"))
    st.markdown(
        clean_html(
            f"""
            <div class="sentinel-champion">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.5rem;">
            <div>
            <div style="font-size:0.68rem;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;opacity:0.7;">Active Champion Model</div>
            <div style="font-size:1.22rem;font-weight:700;margin-top:0.1rem;">{name} <span style="font-size:0.84rem;font-weight:500;opacity:0.72;">({ver})</span></div>
            </div>
            <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
            <span class="risk-badge risk-low">Active</span>
            <span class="risk-badge risk-accent">{cal}</span>
            <span class="risk-badge risk-neutral">{strat}</span>
            </div>
            </div>
            <div class="sentinel-champion-grid">{chip_html}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_shap_factor_columns(shap_exp: dict[str, Any]) -> None:
    """Render positive (risk-increasing) and negative (risk-decreasing) SHAP factors."""
    st.markdown("**Risk-Increasing Drivers**")
    pos = shap_exp.get("positive_contributions") or []
    if pos:
        rows_html = "".join(
            f'<div class="shap-factor-row shap-row-pos">'
            f'<div><div class="shap-factor-label">{html.escape(str(item["label"]))}</div>'
            f'<div class="shap-factor-meta">value = {html.escape(str(item["value"]))}</div></div>'
            f'<div class="shap-factor-val">+{float(item["shap_value"]):.4f}</div>'
            f"</div>"
            for item in pos
        )
        st.markdown(rows_html, unsafe_allow_html=True)
    else:
        st.caption("No positive risk-increasing contributions above baseline.")

    st.markdown("<div style='height:0.35rem;'></div>**Risk-Decreasing Drivers**", unsafe_allow_html=True)
    neg = shap_exp.get("negative_contributions") or []
    if neg:
        rows_html = "".join(
            f'<div class="shap-factor-row shap-row-neg">'
            f'<div><div class="shap-factor-label">{html.escape(str(item["label"]))}</div>'
            f'<div class="shap-factor-meta">value = {html.escape(str(item["value"]))}</div></div>'
            f'<div class="shap-factor-val">{float(item["shap_value"]):.4f}</div>'
            f"</div>"
            for item in neg
        )
        st.markdown(rows_html, unsafe_allow_html=True)
    else:
        st.caption("No risk-decreasing contributions recorded.")


def render_plotly_chart(fig: Any) -> None:
    """Render Plotly figure preserving our enterprise dark/light palette."""
    st.plotly_chart(fig, width="stretch", theme=None)


def set_flash(kind: str, message: str) -> None:
    """Persist a one-shot status banner across st.rerun()."""
    st.session_state["_sentinel_flash"] = (kind, message)


def render_flash() -> None:
    """Render and consume any queued one-shot status banner."""
    flash = st.session_state.pop("_sentinel_flash", None)
    if not flash:
        return
    kind, message = flash
    if kind == "success":
        st.success(message)
    elif kind == "warning":
        st.warning(message)
    elif kind == "error":
        st.error(message)
    else:
        st.info(message)


def navigate_to(section: str) -> None:
    """Safely schedule navigation to another primary section on next rerun."""
    st.session_state["_pending_nav"] = section
    st.rerun()
