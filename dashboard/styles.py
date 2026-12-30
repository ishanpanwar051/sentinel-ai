"""Enterprise FinTech design system (Stripe / Ramp / Linear inspired, Dark & Light)."""

from __future__ import annotations

import html

import streamlit as st

SENTINEL_LOGO_SVG = (
    '<svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="32" height="32" rx="8" fill="#2563EB"/>'
    '<path d="M16 6.5L23.5 9.6V15.6C23.5 20.4 20.3 24.3 16 25.8C11.7 24.3 8.5 20.4 8.5 15.6V9.6L16 6.5Z" '
    'stroke="#FFFFFF" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="M11.6 16.2H13.8L15.1 13.1L17.1 19L18.4 16.2H20.4" '
    'stroke="#FFFFFF" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)


def clean_html(markup: str) -> str:
    """Strip indentation and blank lines so CommonMark never parses HTML as a code block."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def get_theme_palette(theme: str) -> dict[str, str]:
    if theme == "Light":
        return {
            "bg": "#F8FAFC",
            "sidebar_bg": "#FFFFFF",
            "surface": "#FFFFFF",
            "surface_alt": "#F1F5F9",
            "border": "#E2E8F0",
            "border_strong": "#CBD5E1",
            "grid": "rgba(15, 23, 42, 0.06)",
            "text": "#0F172A",
            "muted": "#64748B",
            "accent": "#2563EB",
            "accent_hover": "#1D4ED8",
            "accent_2": "#475569",
            "accent_soft": "rgba(37, 99, 235, 0.08)",
            "low": "#059669",
            "low_soft": "rgba(5, 150, 105, 0.09)",
            "medium": "#D97706",
            "medium_soft": "rgba(217, 119, 6, 0.09)",
            "high": "#DC2626",
            "high_soft": "rgba(220, 38, 38, 0.09)",
            "shadow": "0 1px 2px rgba(15, 23, 42, 0.04)",
            "plotly_template": "plotly_white",
        }
    return {
        "bg": "#0B1120",
        "sidebar_bg": "#0D1424",
        "surface": "#111827",
        "surface_alt": "#182235",
        "border": "#1F2937",
        "border_strong": "#334155",
        "grid": "rgba(148, 163, 184, 0.10)",
        "text": "#F9FAFB",
        "muted": "#9CA3AF",
        "accent": "#2563EB",
        "accent_hover": "#3B82F6",
        "accent_2": "#64748B",
        "accent_soft": "rgba(37, 99, 235, 0.14)",
        "low": "#10B981",
        "low_soft": "rgba(16, 185, 129, 0.12)",
        "medium": "#F59E0B",
        "medium_soft": "rgba(245, 158, 11, 0.12)",
        "high": "#EF4444",
        "high_soft": "rgba(239, 68, 68, 0.12)",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.25)",
        "plotly_template": "plotly_dark",
    }


def inject_theme_css(theme: str) -> dict[str, str]:
    p = get_theme_palette(theme)
    st.markdown(
        clean_html(
            f"""
            <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                -webkit-font-smoothing: antialiased;
                -moz-osx-font-smoothing: grayscale;
            }}
            .stApp {{
                background-color: {p['bg']};
                color: {p['text']};
            }}
            header[data-testid="stHeader"] {{
                background-color: transparent !important;
            }}
            header[data-testid="stHeader"] button,
            header[data-testid="stHeader"] span,
            header[data-testid="stHeader"] svg {{
                color: {p['muted']} !important;
            }}
            .block-container {{
                padding-top: 2.35rem;
                padding-bottom: 2.5rem;
                max-width: 1440px;
            }}

            /* Minimal scrollbars */
            ::-webkit-scrollbar {{ width: 7px; height: 7px; }}
            ::-webkit-scrollbar-track {{ background: transparent; }}
            ::-webkit-scrollbar-thumb {{ background: {p['border_strong']}; border-radius: 999px; }}
            ::-webkit-scrollbar-thumb:hover {{ background: {p['muted']}; }}

            /* Sidebar */
            section[data-testid="stSidebar"] {{
                background-color: {p['sidebar_bg']};
                border-right: 1px solid {p['border']};
            }}
            section[data-testid="stSidebar"] > div:first-child {{
                padding-top: 1rem;
            }}
            div[data-testid="stSidebarNav"] {{ display: none !important; }}
            section[data-testid="stSidebar"] hr {{
                margin: 0.75rem 0;
                border-color: {p['border']};
            }}
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3,
            section[data-testid="stSidebar"] h4,
            .stApp [data-testid="stMarkdownContainer"] h1,
            .stApp [data-testid="stMarkdownContainer"] h2,
            .stApp [data-testid="stMarkdownContainer"] h3,
            .stApp [data-testid="stMarkdownContainer"] h4,
            .stApp [data-testid="stMarkdownContainer"] p,
            .stApp [data-testid="stMarkdownContainer"] li,
            .stApp label[data-testid="stWidgetLabel"] p {{
                color: {p['text']};
            }}
            .stApp label[data-testid="stWidgetLabel"] p {{
                font-size: 0.80rem;
                font-weight: 500;
                color: {p['muted']} !important;
            }}
            .stApp [data-testid="stCaptionContainer"] p {{
                color: {p['muted']} !important;
                font-size: 0.77rem;
                line-height: 1.45;
            }}
            .stApp [data-testid="stMarkdownContainer"] code,
            .stApp [data-testid="stCaptionContainer"] code {{
                background-color: {p['surface_alt']} !important;
                color: {p['text']} !important;
                padding: 0.1rem 0.35rem;
                border-radius: 5px;
                font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                font-size: 0.80em;
                border: 1px solid {p['border']};
            }}

            /* Sidebar navigation items (Linear/Stripe style) */
            section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {{
                gap: 0.16rem;
            }}
            section[data-testid="stSidebar"] .stRadio label[data-testid="stRadioOption"],
            section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {{
                border: 1px solid transparent;
                border-radius: 8px;
                padding: 0.44rem 0.68rem;
                margin: 0;
                width: 100%;
                transition: background-color 0.12s ease, border-color 0.12s ease;
            }}
            section[data-testid="stSidebar"] .stRadio label[data-testid="stRadioOption"]:hover,
            section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {{
                background-color: {p['surface_alt']};
            }}
            section[data-testid="stSidebar"] .stRadio label[data-testid="stRadioOption"]:has(input:checked),
            section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {{
                background-color: {p['accent_soft']} !important;
                border-color: rgba(37, 99, 235, 0.28) !important;
            }}
            section[data-testid="stSidebar"] .stRadio label[data-testid="stRadioOption"]:has(input:checked) p,
            section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) p {{
                color: {p['accent']} !important;
                font-weight: 600 !important;
            }}
            .stApp input[type="radio"] {{
                accent-color: {p['accent']};
            }}

            /* Buttons (solid, restrained, enterprise) */
            .stApp button[kind="primary"],
            .stApp button[kind="primaryFormSubmit"] {{
                background-color: {p['accent']} !important;
                border: 1px solid {p['accent']} !important;
                color: #FFFFFF !important;
                font-weight: 500 !important;
                font-size: 0.85rem !important;
                border-radius: 8px !important;
                box-shadow: none !important;
                transition: background-color 0.12s ease;
            }}
            .stApp button[kind="primary"]:hover,
            .stApp button[kind="primaryFormSubmit"]:hover {{
                background-color: {p['accent_hover']} !important;
                border-color: {p['accent_hover']} !important;
            }}
            .stApp button[kind="primary"] p,
            .stApp button[kind="primaryFormSubmit"] p {{
                color: #FFFFFF !important;
            }}
            .stApp button[kind="secondary"],
            .stApp button[kind="secondaryFormSubmit"],
            section[data-testid="stSidebar"] button:not([kind="primary"]):not([kind="primaryFormSubmit"]) {{
                background-color: {p['surface']} !important;
                color: {p['text']} !important;
                border: 1px solid {p['border_strong']} !important;
                border-radius: 8px !important;
                font-weight: 500 !important;
                font-size: 0.84rem !important;
                box-shadow: none !important;
                transition: background-color 0.12s ease, border-color 0.12s ease;
            }}
            .stApp button[kind="secondary"]:hover,
            .stApp button[kind="secondaryFormSubmit"]:hover {{
                background-color: {p['surface_alt']} !important;
                border-color: {p['accent']} !important;
            }}

            /* Inputs, Selects, Forms, Tabs, Expanders, DataFrames */
            .stApp [data-baseweb="input"],
            .stApp [data-baseweb="base-input"],
            .stApp [data-testid="stTextInputRootElement"],
            .stApp [data-testid="stNumberInputContainer"],
            .stApp [data-baseweb="select"] > div {{
                background-color: {p['surface_alt']} !important;
                color: {p['text']} !important;
                border-color: {p['border']} !important;
                border-radius: 8px !important;
                box-shadow: none !important;
            }}
            .stApp [data-baseweb="select"] > div > div:last-child,
            .stApp [data-baseweb="select"] [data-baseweb="icon"],
            .stApp [data-baseweb="select"] svg {{
                background-color: transparent !important;
                color: {p['muted']} !important;
                fill: {p['muted']} !important;
            }}
            .stApp [data-baseweb="select"] button {{
                background-color: transparent !important;
                color: {p['muted']} !important;
                border: none !important;
            }}
            .stApp input,
            .stApp textarea {{
                background-color: {p['surface_alt']} !important;
                color: {p['text']} !important;
                border-color: {p['border']} !important;
                font-size: 0.87rem !important;
            }}
            .stApp input::placeholder,
            .stApp textarea::placeholder {{
                color: {p['muted']} !important;
                opacity: 0.72 !important;
            }}
            .stApp [data-baseweb="input"]:focus-within,
            .stApp [data-testid="stNumberInputContainer"]:focus-within,
            .stApp [data-baseweb="select"] > div:focus-within {{
                border-color: {p['accent']} !important;
                box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.18) !important;
            }}
            .stApp [data-testid="stNumberInputStepDown"],
            .stApp [data-testid="stNumberInputStepUp"] {{
                background-color: {p['surface']} !important;
                color: {p['muted']} !important;
                border-color: {p['border']} !important;
            }}
            .stApp [data-testid="stForm"] {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 12px;
                padding: 1.05rem 1.15rem;
                box-shadow: {p['shadow']};
            }}
            .stApp div[data-testid="stVerticalBlockBorderWrapper"] {{
                border-color: {p['border']} !important;
                border-radius: 12px !important;
                background-color: {p['surface']};
            }}
            .stApp [data-testid="stDataFrame"] {{
                border: 1px solid {p['border']};
                border-radius: 12px;
                overflow: hidden;
            }}
            .stApp [data-baseweb="tab-list"] {{
                gap: 0.25rem;
                border-bottom: 1px solid {p['border']};
                margin-bottom: 1rem;
            }}
            .stApp button[data-baseweb="tab"] {{
                color: {p['muted']} !important;
                padding: 0.5rem 0.9rem !important;
                font-size: 0.85rem !important;
                font-weight: 500;
            }}
            .stApp button[data-baseweb="tab"][aria-selected="true"] {{
                color: {p['text']} !important;
                font-weight: 600;
            }}
            .stApp [data-baseweb="tab-highlight"] {{
                background-color: {p['accent']} !important;
                height: 2px !important;
            }}
            .stApp [data-testid="stExpander"] {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 12px;
                overflow: hidden;
            }}
            .stApp [data-testid="stAlert"] > div,
            .stApp [data-baseweb="notification"],
            .stApp [data-testid="stNotification"] {{
                background-color: {p['surface_alt']} !important;
                color: {p['text']} !important;
                border: 1px solid {p['border']} !important;
                border-radius: 10px !important;
                font-size: 0.85rem;
            }}
            .stApp [data-testid="stAlert"] p,
            .stApp [data-testid="stAlert"] span,
            .stApp [data-baseweb="notification"] p,
            .stApp [data-baseweb="notification"] span {{
                color: {p['text']} !important;
            }}
            .stApp [data-testid="stMetricLabel"] p,
            .stApp [data-testid="stMetricValue"] {{
                color: {p['text']} !important;
                font-variant-numeric: tabular-nums;
            }}

            /* Brand & Sidebar Profile */
            .sx-brand {{
                display: flex;
                align-items: center;
                gap: 0.6rem;
                padding: 0.1rem 0 0.35rem 0;
            }}
            .sx-brand-name {{
                font-size: 1.05rem;
                font-weight: 700;
                letter-spacing: -0.02em;
                color: {p['text']};
                line-height: 1.15;
            }}
            .sx-brand-sub {{
                font-size: 0.70rem;
                color: {p['muted']};
                line-height: 1.2;
            }}
            .sx-user-card {{
                display: flex;
                align-items: center;
                gap: 0.62rem;
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 10px;
                padding: 0.56rem 0.68rem;
                margin-bottom: 0.45rem;
            }}
            .sx-avatar {{
                width: 32px;
                height: 32px;
                border-radius: 999px;
                background-color: {p['accent']};
                color: #FFFFFF;
                font-size: 0.72rem;
                font-weight: 600;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
            }}
            .sx-user-name {{
                font-size: 0.81rem;
                font-weight: 600;
                color: {p['text']};
                line-height: 1.2;
            }}
            .sx-user-email {{
                font-size: 0.69rem;
                color: {p['muted']};
                word-break: break-all;
            }}
            .sx-sidebar-note {{
                font-size: 0.70rem;
                color: {p['muted']};
                line-height: 1.45;
                background: {p['surface_alt']};
                border: 1px solid {p['border']};
                border-radius: 10px;
                padding: 0.58rem 0.68rem;
            }}

            /* Top Utility Header Bar */
            .sx-topbar {{
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                justify-content: space-between;
                gap: 0.7rem;
                padding: 0.72rem 1rem;
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 12px;
                margin-bottom: 1.05rem;
                box-shadow: {p['shadow']};
            }}
            .sx-topbar-left {{
                display: flex;
                align-items: center;
                gap: 0.58rem;
            }}
            .sx-topbar-crumb {{
                font-size: 0.88rem;
                font-weight: 600;
                color: {p['text']};
                letter-spacing: -0.01em;
            }}
            .sx-topbar-sep {{
                color: {p['border_strong']};
                font-size: 0.9rem;
            }}
            .sx-topbar-meta {{
                font-size: 0.78rem;
                color: {p['muted']};
            }}
            .sx-pill-row {{
                display: flex;
                flex-wrap: wrap;
                gap: 0.4rem;
                align-items: center;
            }}
            .sx-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.36rem;
                padding: 0.22rem 0.6rem;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 500;
                background: {p['surface_alt']};
                color: {p['text']};
                border: 1px solid {p['border']};
                white-space: nowrap;
            }}
            .sx-pill-sim {{
                background: {p['medium_soft']};
                color: {p['medium']};
                border-color: rgba(245, 158, 11, 0.28);
                font-weight: 600;
            }}
            .sx-dot {{
                width: 6.5px;
                height: 6.5px;
                border-radius: 999px;
                display: inline-block;
            }}
            .sx-dot-low {{ background: {p['low']}; }}
            .sx-dot-medium {{ background: {p['medium']}; }}
            .sx-dot-high {{ background: {p['high']}; }}
            .sx-dot-accent {{ background: {p['accent']}; }}

            /* Section Header */
            .sx-section {{
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: flex-end;
                gap: 0.5rem;
                margin: 0.25rem 0 0.85rem 0;
            }}
            .sx-section-title {{
                font-size: 1.18rem;
                font-weight: 600;
                letter-spacing: -0.02em;
                color: {p['text']};
                display: inline-flex;
                align-items: center;
                gap: 0.48rem;
                line-height: 1.3;
            }}
            .sx-section-sub {{
                font-size: 0.81rem;
                color: {p['muted']};
                margin-top: 0.14rem;
            }}

            /* KPI Cards (Stripe/Ramp flat enterprise cards) */
            .sentinel-card {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 12px;
                padding: 0.95rem 1.08rem;
                margin-bottom: 0.72rem;
                min-height: 108px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                box-shadow: {p['shadow']};
            }}
            .sentinel-kpi-top {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.4rem;
                margin-bottom: 0.45rem;
            }}
            .sentinel-kpi-label {{
                font-size: 0.76rem;
                font-weight: 500;
                color: {p['muted']};
                display: inline-flex;
                align-items: center;
                gap: 0.36rem;
                min-width: 0;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            .sentinel-kpi-dot {{
                width: 7px;
                height: 7px;
                border-radius: 999px;
                flex-shrink: 0;
            }}
            .sentinel-kpi-value {{
                font-size: clamp(1.22rem, 1.48vw, 1.62rem);
                font-weight: 700;
                color: {p['text']};
                font-variant-numeric: tabular-nums;
                letter-spacing: -0.025em;
                line-height: 1.2;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            .sentinel-kpi-sub {{
                font-size: 0.74rem;
                color: {p['muted']};
                margin-top: 0.3rem;
            }}

            /* Surface Panels & Key-Value Rows */
            .sentinel-surface {{
                background-color: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 12px;
                padding: 0.95rem 1.08rem;
                margin-bottom: 0.75rem;
                box-shadow: {p['shadow']};
            }}
            .sentinel-surface-title {{
                font-size: 0.74rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: {p['muted']};
                margin-bottom: 0.55rem;
                display: flex;
                align-items: center;
                gap: 0.38rem;
            }}
            .sentinel-surface-row {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.65rem;
                padding: 0.34rem 0;
                border-bottom: 1px solid {p['grid']};
                font-size: 0.82rem;
            }}
            .sentinel-surface-row:last-child {{ border-bottom: none; }}
            .sentinel-surface-key {{ color: {p['muted']}; }}
            .sentinel-surface-val {{
                color: {p['text']};
                font-weight: 600;
                font-variant-numeric: tabular-nums;
                text-align: right;
            }}

            /* Semantic Badges */
            .risk-badge {{
                display: inline-flex;
                align-items: center;
                gap: 0.28rem;
                padding: 0.16rem 0.55rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.70rem;
                letter-spacing: 0.02em;
                white-space: nowrap;
            }}
            .risk-low {{ background: {p['low_soft']}; color: {p['low']}; border: 1px solid rgba(16, 185, 129, 0.28); }}
            .risk-medium {{ background: {p['medium_soft']}; color: {p['medium']}; border: 1px solid rgba(245, 158, 11, 0.28); }}
            .risk-high {{ background: {p['high_soft']}; color: {p['high']}; border: 1px solid rgba(239, 68, 68, 0.28); }}
            .risk-accent {{ background: {p['accent_soft']}; color: {p['accent']}; border: 1px solid rgba(37, 99, 235, 0.28); }}
            .risk-neutral {{ background: {p['surface_alt']}; color: {p['muted']}; border: 1px solid {p['border']}; }}

            /* Alert Feed Rows, Health Strip & Indicator Cards */
            .sx-list-row {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                padding: 0.62rem 0.8rem;
                border: 1px solid {p['border']};
                border-radius: 10px;
                background: {p['surface']};
                margin-bottom: 0.45rem;
            }}
            .sx-list-primary {{
                font-size: 0.83rem;
                font-weight: 600;
                color: {p['text']};
                font-variant-numeric: tabular-nums;
            }}
            .sx-list-secondary {{
                font-size: 0.74rem;
                color: {p['muted']};
                margin-top: 0.1rem;
            }}
            .sx-health-grid {{
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.65rem;
                margin-bottom: 0.75rem;
            }}
            .sx-health-cell {{
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 10px;
                padding: 0.68rem 0.82rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.4rem;
            }}
            .sx-health-k {{ font-size: 0.76rem; color: {p['muted']}; font-weight: 500; }}
            .sx-health-v {{ font-size: 0.78rem; color: {p['text']}; font-weight: 600; display: inline-flex; align-items: center; gap: 0.34rem; }}

            .sx-ind-grid {{
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.65rem;
                margin: 0.5rem 0 0.85rem 0;
            }}
            .sx-ind-card {{
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 10px;
                padding: 0.75rem 0.85rem;
            }}
            .sx-ind-title {{ font-size: 0.79rem; font-weight: 600; color: {p['text']}; margin-top: 0.25rem; }}
            .sx-ind-desc {{ font-size: 0.74rem; color: {p['muted']}; margin-top: 0.18rem; line-height: 1.4; }}

            /* Probability vs Risk Index Distinction Strip */
            .sx-dual-score {{
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.65rem;
                margin-bottom: 0.65rem;
            }}
            .sx-dual-box {{
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 12px;
                padding: 0.82rem 0.95rem;
            }}
            .sx-dual-label {{ font-size: 0.72rem; font-weight: 500; color: {p['muted']}; }}
            .sx-dual-num {{ font-size: 1.55rem; font-weight: 700; color: {p['text']}; font-variant-numeric: tabular-nums; letter-spacing: -0.025em; margin: 0.15rem 0; }}
            .sx-dual-note {{ font-size: 0.70rem; color: {p['muted']}; line-height: 1.35; }}

            /* Customer Profile Cards */
            .sx-cust-card {{
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 12px;
                padding: 0.82rem 0.95rem;
                margin-bottom: 0.65rem;
            }}
            .sx-cust-card-active {{
                border-color: {p['accent']};
                background: {p['accent_soft']};
            }}
            .sx-cust-id {{ font-size: 0.88rem; font-weight: 600; color: {p['text']}; font-variant-numeric: tabular-nums; }}
            .sx-cust-meta {{ font-size: 0.74rem; color: {p['muted']}; margin-top: 0.25rem; font-variant-numeric: tabular-nums; }}

            /* Champion Spotlight */
            .sentinel-champion {{
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-left: 3px solid {p['accent']};
                border-radius: 12px;
                padding: 1rem 1.2rem;
                margin-bottom: 0.9rem;
            }}
            .sentinel-champion-grid {{
                display: grid;
                grid-template-columns: repeat(9, minmax(0, 1fr));
                gap: 0.5rem;
                margin-top: 0.8rem;
            }}
            .sentinel-stat-chip {{
                background: {p['surface_alt']};
                border: 1px solid {p['border']};
                border-radius: 8px;
                padding: 0.48rem 0.6rem;
            }}
            .sentinel-stat-chip-k {{ font-size: 0.65rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.04em; color: {p['muted']}; }}
            .sentinel-stat-chip-v {{ font-size: 0.94rem; font-weight: 600; color: {p['text']}; font-variant-numeric: tabular-nums; margin-top: 0.12rem; }}

            /* Empty States, Alert Rows & SHAP Rows */
            .sentinel-empty-card {{
                background: {p['surface']};
                border: 1px dashed {p['border_strong']};
                border-radius: 12px;
                padding: 1.4rem 1.6rem;
                margin: 0.65rem 0;
                text-align: center;
            }}
            .sentinel-empty-title {{ font-weight: 600; font-size: 0.96rem; color: {p['text']}; margin-bottom: 0.26rem; }}
            .sentinel-empty-msg {{ font-size: 0.82rem; color: {p['muted']}; max-width: 580px; margin: 0 auto; }}
            .sentinel-empty-hint {{
                display: inline-block;
                margin-top: 0.65rem;
                padding: 0.22rem 0.62rem;
                border-radius: 999px;
                background: {p['accent_soft']};
                color: {p['accent']};
                font-size: 0.75rem;
                font-weight: 500;
            }}
            .sentinel-alert-row {{
                display: flex;
                gap: 0.65rem;
                align-items: flex-start;
                border: 1px solid {p['border']};
                border-radius: 10px;
                padding: 0.68rem 0.85rem;
                margin-bottom: 0.5rem;
            }}
            .sentinel-alert-high {{ border-left: 3px solid {p['high']}; background: {p['high_soft']}; }}
            .sentinel-alert-medium {{ border-left: 3px solid {p['medium']}; background: {p['medium_soft']}; }}
            .sentinel-alert-title {{ font-size: 0.82rem; font-weight: 600; color: {p['text']}; }}
            .sentinel-alert-detail {{ font-size: 0.76rem; color: {p['muted']}; margin-top: 0.1rem; line-height: 1.4; }}

            .shap-factor-row {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.6rem;
                padding: 0.42rem 0.66rem;
                border-radius: 8px;
                margin-bottom: 0.32rem;
                border: 1px solid {p['border']};
                font-size: 0.80rem;
            }}
            .shap-row-pos {{ background: {p['high_soft']}; border-left: 3px solid {p['high']}; }}
            .shap-row-neg {{ background: {p['low_soft']}; border-left: 3px solid {p['low']}; }}
            .shap-factor-label {{ font-weight: 500; color: {p['text']}; }}
            .shap-factor-meta {{ color: {p['muted']}; font-size: 0.71rem; font-variant-numeric: tabular-nums; }}
            .shap-factor-val {{ font-weight: 600; font-size: 0.79rem; font-variant-numeric: tabular-nums; white-space: nowrap; color: {p['text']}; }}

            .sentinel-tag-chip {{
                display: inline-block;
                padding: 0.16rem 0.5rem;
                border-radius: 6px;
                background: {p['surface_alt']};
                border: 1px solid {p['border']};
                color: {p['text']};
                font-size: 0.74rem;
                margin: 0.12rem 0.18rem 0.12rem 0;
            }}

            /* Simulation Notice Strip */
            .sx-sim-bar {{
                display: flex;
                align-items: center;
                gap: 0.48rem;
                background: {p['medium_soft']};
                border: 1px solid rgba(245, 158, 11, 0.25);
                border-radius: 10px;
                padding: 0.48rem 0.78rem;
                margin-bottom: 0.85rem;
                font-size: 0.78rem;
                color: {p['text']};
            }}

            /* Unauthenticated Sign-In Overview */
            .sx-login-panel {{
                background: {p['surface']};
                border: 1px solid {p['border']};
                border-radius: 14px;
                padding: 1.75rem 1.9rem;
                margin-bottom: 0.9rem;
                box-shadow: {p['shadow']};
            }}
            .sx-pillar-grid {{
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.75rem;
                margin-top: 1.25rem;
            }}
            .sx-pillar {{
                background: {p['surface_alt']};
                border: 1px solid {p['border']};
                border-radius: 10px;
                padding: 0.88rem 0.92rem;
            }}
            .sx-pillar-title {{ font-size: 0.86rem; font-weight: 600; color: {p['text']}; margin-top: 0.35rem; }}
            .sx-pillar-desc {{ font-size: 0.76rem; color: {p['muted']}; line-height: 1.45; margin-top: 0.2rem; }}

            /* Responsive Breakpoints */
            @media (max-width: 1280px) {{
                .sentinel-champion-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
            }}
            @media (max-width: 1120px) {{
                .sx-pillar-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
                .sx-health-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
                .sx-ind-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
                .stApp [data-testid="stHorizontalBlock"] {{
                    flex-wrap: wrap !important;
                    gap: 0.65rem !important;
                }}
                .stApp [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                    flex: 1 1 calc(50% - 0.65rem) !important;
                    min-width: 185px !important;
                }}
            }}
            @media (max-width: 768px) {{
                .block-container {{ padding-left: 0.75rem; padding-right: 0.75rem; }}
                .sx-pillar-grid,
                .sx-ind-grid,
                .sx-dual-score {{ grid-template-columns: 1fr; }}
                .sentinel-kpi-value {{ font-size: 1.18rem !important; }}
            }}
            @media (max-width: 560px) {{
                .sx-health-grid {{ grid-template-columns: 1fr; }}
                .stApp [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
                    flex: 1 1 100% !important;
                    min-width: 100% !important;
                }}
            }}
            </style>
            """
        ),
        unsafe_allow_html=True,
    )
    return p


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    tone: str | None = None,
    palette: dict[str, str] | None = None,
    icon_svg: str = "",
) -> None:
    color = palette[tone] if (tone and palette and tone in palette) else None
    dot_html = (
        f'<span class="sentinel-kpi-dot" style="background-color:{color};"></span>'
        if color
        else ""
    )
    safe_label = html.escape(str(label))
    safe_val = html.escape(str(value))
    safe_sub = html.escape(str(subtitle))
    st.markdown(
        clean_html(
            f"""
            <div class="sentinel-card">
            <div>
            <div class="sentinel-kpi-top">
            <div class="sentinel-kpi-label">{icon_svg}{safe_label}</div>
            {dot_html}
            </div>
            <div class="sentinel-kpi-value" title="{safe_val}">{safe_val}</div>
            </div>
            <div class="sentinel-kpi-sub">{safe_sub}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_risk_badge(risk_category: str) -> str:
    cls = "risk-low"
    if risk_category == "Medium Risk":
        cls = "risk-medium"
    elif risk_category == "High Risk":
        cls = "risk-high"
    return f'<span class="risk-badge {cls}">{html.escape(str(risk_category))}</span>'


def render_status_badge(status: str) -> str:
    s = str(status).lower()
    if s in ("open", "pending_approval", "escalated", "medium", "warn", "fallback"):
        cls = "risk-medium"
    elif s in ("simulated_blocked", "fraud", "high", "drift_detected", "error"):
        cls = "risk-high"
    elif s in ("approved_genuine", "approved_active", "healthy", "ready", "ok", "connected", "genuine", "up"):
        cls = "risk-low"
    else:
        cls = "risk-neutral"
    label = str(status).replace("_", " ").title()
    return f'<span class="risk-badge {cls}">{html.escape(label)}</span>'
