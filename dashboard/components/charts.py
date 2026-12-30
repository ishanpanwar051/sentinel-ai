"""Interactive Plotly visualizations honoring SentinelAI Dark/Light FinTech theme."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _pretty_label(raw: str) -> str:
    return str(raw).replace("_", " ").title()


def _apply_fintech_layout(
    fig: go.Figure,
    palette: dict[str, str],
    *,
    title: str | None = None,
    height: int = 290,
    show_legend: bool = True,
) -> go.Figure:
    layout_kwargs: dict[str, Any] = {
        "template": palette["plotly_template"],
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, sans-serif", "color": palette["text"], "size": 11.5},
        "margin": dict(l=28, r=20, t=72 if title else 24, b=40),
        "showlegend": show_legend,
        "legend": dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            title_text="",
            font={"size": 11, "color": palette["muted"]},
            bgcolor="rgba(0,0,0,0)",
        ),
        "hoverlabel": dict(
            bgcolor=palette["surface"],
            bordercolor=palette["border"],
            font=dict(family="Inter, sans-serif", color=palette["text"], size=12),
        ),
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 13.5, "color": palette["text"]},
            "x": 0.0,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
        }
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor=palette["grid"],
        zeroline=False,
        title_font={"color": palette["muted"], "size": 11},
        tickfont={"color": palette["muted"], "size": 11},
    )
    fig.update_yaxes(
        gridcolor=palette["grid"],
        zeroline=False,
        automargin=True,
        title_font={"color": palette["muted"], "size": 11},
        tickfont={"color": palette["muted"], "size": 11},
    )
    return fig


def build_risk_gauge(risk_score: int, palette: dict[str, str]) -> go.Figure:
    bar_color = (
        palette["low"]
        if risk_score <= 29
        else (palette["medium"] if risk_score <= 69 else palette["high"])
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={
                "suffix": " / 100",
                "font": {"size": 26, "family": "Inter, sans-serif", "color": palette["text"]},
            },
            title={"text": "Composite Risk Index", "font": {"size": 14, "color": palette["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickfont": {"color": palette["muted"], "size": 10}},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 1,
                "bordercolor": palette["border"],
                "steps": [
                    {"range": [0, 29], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [30, 69], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.20)"},
                ],
                "threshold": {"line": {"color": palette["high"], "width": 3}, "value": 70},
            },
        )
    )
    fig.update_layout(
        template=palette["plotly_template"],
        height=220,
        margin=dict(l=24, r=24, t=42, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": palette["text"]},
    )
    return fig


def build_fraud_trends_chart(trends: list[dict[str, Any]], palette: dict[str, str]) -> go.Figure:
    df = pd.DataFrame(trends)
    fig = go.Figure()
    if not df.empty:
        df["fraud_rate_pct"] = (
            df["flagged_transactions"] / df["total_transactions"].clip(lower=1) * 100.0
        ).round(2)
        fig.add_trace(
            go.Bar(
                x=df["date"],
                y=df["flagged_transactions"],
                name="Flagged Fraud",
                marker_color=palette["high"],
                opacity=0.84,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["avg_risk_score"],
                name="Avg Risk Score",
                yaxis="y2",
                mode="lines+markers",
                marker=dict(size=5),
                line=dict(color=palette["medium"], width=2.4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["fraud_rate_pct"],
                name="Flagged Rate (%)",
                yaxis="y2",
                mode="lines",
                line=dict(color=palette["accent"], width=2, dash="dot"),
            )
        )
        if "avg_fraud_probability" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["date"],
                    y=(df["avg_fraud_probability"].fillna(0.0) * 100.0).round(2),
                    name="Avg Fraud Prob (%)",
                    yaxis="y2",
                    mode="lines+markers",
                    marker=dict(size=4),
                    line=dict(color=palette["low"], width=1.8, dash="dash"),
                )
            )
    fig.update_layout(
        hovermode="x unified",
        yaxis=dict(title="Flagged Count"),
        yaxis2=dict(title="Risk Score / Rate (%)", overlaying="y", side="right", range=[0, 102]),
    )
    return _apply_fintech_layout(fig, palette, title="Fraud Trends & Average Risk Score", height=295)


def build_transaction_volume_chart(trends: list[dict[str, Any]], palette: dict[str, str]) -> go.Figure:
    df = pd.DataFrame(trends)
    fig = go.Figure()
    if not df.empty:
        fig.add_trace(
            go.Bar(
                x=df["date"],
                y=df["total_transactions"],
                name="Transactions",
                marker_color=palette["accent"],
                opacity=0.80,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["total_amount"],
                name="Exposure ($ USD)",
                yaxis="y2",
                mode="lines+markers",
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.09)",
                line=dict(color=palette["low"], width=2.0),
            )
        )
    fig.update_layout(
        hovermode="x unified",
        yaxis=dict(title="Transaction Count"),
        yaxis2=dict(title="Dollar Volume ($)", overlaying="y", side="right"),
    )
    return _apply_fintech_layout(fig, palette, title="Transaction Activity & Volume ($)", height=295)


def build_risk_distribution_chart(
    risk_distribution: dict[str, int], palette: dict[str, str]
) -> go.Figure:
    names = list(risk_distribution.keys())
    values = list(risk_distribution.values())
    total = int(sum(values))
    fig = px.pie(
        names=names,
        values=values,
        color=names,
        color_discrete_map={
            "Low Risk": palette["low"],
            "Medium Risk": palette["medium"],
            "High Risk": palette["high"],
        },
        hole=0.62,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        textfont=dict(size=12, color="#FFFFFF"),
        marker=dict(line=dict(color=palette["surface"], width=2.5)),
        hovertemplate="%{label}<br>%{value:,} txns (%{percent})<extra></extra>",
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:{palette['muted']}'>Scored</span>",
        x=0.5,
        y=0.5,
        font=dict(size=18, color=palette["text"], family="Inter, sans-serif"),
        showarrow=False,
    )
    return _apply_fintech_layout(fig, palette, title="Fraud Risk Distribution", height=295)


def build_risk_score_histogram(transactions: list[dict[str, Any]], palette: dict[str, str]) -> go.Figure:
    df = pd.DataFrame(transactions)
    fig = go.Figure()
    if not df.empty and "risk_score" in df.columns:
        valid = df.dropna(subset=["risk_score"]).copy()
        valid["Risk Tier"] = valid.get("risk_category", "Low Risk")
        fig = px.histogram(
            valid,
            x="risk_score",
            nbins=20,
            color="Risk Tier",
            color_discrete_map={
                "Low Risk": palette["low"],
                "Medium Risk": palette["medium"],
                "High Risk": palette["high"],
            },
            category_orders={"Risk Tier": ["Low Risk", "Medium Risk", "High Risk"]},
        )
        fig.add_vline(
            x=30,
            line_dash="dot",
            line_color=palette["medium"],
            annotation_text="Med (30)",
            annotation_font_color=palette["medium"],
        )
        fig.add_vline(
            x=70,
            line_dash="dash",
            line_color=palette["high"],
            annotation_text="High (70)",
            annotation_font_color=palette["high"],
        )
    fig.update_xaxes(title="Composite Risk Score (0–100)", range=[0, 100])
    fig.update_yaxes(title="Transactions")
    return _apply_fintech_layout(fig, palette, title="Risk Score Distribution", height=290)


def build_payment_method_chart(pm_breakdown: list[dict[str, Any]], palette: dict[str, str]) -> go.Figure:
    df = pd.DataFrame(pm_breakdown)
    fig = go.Figure()
    if not df.empty:
        df = df.copy()
        df["Payment Rail"] = df["payment_method"].apply(_pretty_label)
        fig.add_trace(
            go.Bar(
                x=df["Payment Rail"],
                y=df["total_count"],
                name="Total Volume",
                marker_color=palette["accent"],
                opacity=0.88,
            )
        )
        fig.add_trace(
            go.Bar(
                x=df["Payment Rail"],
                y=df["flagged_count"],
                name="Flagged Fraud",
                marker_color=palette["high"],
                opacity=0.92,
            )
        )
        fig.update_layout(barmode="group")
    fig.update_xaxes(title="")
    fig.update_yaxes(title="Transaction Count")
    return _apply_fintech_layout(
        fig, palette, title="Volume & Flagged Fraud by Payment Rail", height=280
    )


def build_hourly_activity_patterns_chart(
    transactions: list[dict[str, Any]], palette: dict[str, str]
) -> go.Figure:
    df = pd.DataFrame(transactions)
    fig = go.Figure()
    if not df.empty and "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
        df["hour_utc"] = df["timestamp"].dt.hour
        df["flagged_num"] = df.get("is_fraud_predicted", False).fillna(False).astype(int)
        agg = (
            df.groupby("hour_utc", as_index=False)
            .agg(total_tx=("transaction_id", "count"), flagged_tx=("flagged_num", "sum"))
            .sort_values("hour_utc")
        )
        fig.add_trace(
            go.Bar(
                x=agg["hour_utc"],
                y=agg["total_tx"],
                name="Total Transactions",
                marker_color=palette["accent"],
                opacity=0.80,
            )
        )
        fig.add_trace(
            go.Bar(
                x=agg["hour_utc"],
                y=agg["flagged_tx"],
                name="Flagged Fraud",
                marker_color=palette["high"],
            )
        )
    fig.update_layout(barmode="overlay", hovermode="x unified")
    fig.update_xaxes(title="Hour of Day (UTC)", dtick=2)
    fig.update_yaxes(title="Transactions")
    return _apply_fintech_layout(fig, palette, title="Hourly Activity Patterns (UTC)", height=280)


def build_merchant_category_patterns_chart(
    transactions: list[dict[str, Any]], palette: dict[str, str]
) -> go.Figure:
    df = pd.DataFrame(transactions)
    fig = go.Figure()
    if not df.empty and "merchant_category" in df.columns:
        agg = (
            df.groupby("merchant_category", as_index=False)
            .agg(
                tx_count=("transaction_id", "count"),
                avg_risk=("risk_score", "mean"),
                total_amount=("amount", "sum"),
            )
            .sort_values("tx_count", ascending=True)
        )
        agg["label"] = agg["merchant_category"].apply(_pretty_label)
        fig.add_trace(
            go.Bar(
                x=agg["tx_count"],
                y=agg["label"],
                orientation="h",
                name="Transaction Volume",
                marker=dict(
                    color=agg["avg_risk"].fillna(0.0),
                    colorscale=[[0.0, palette["low"]], [0.5, palette["medium"]], [1.0, palette["high"]]],
                    colorbar=dict(title="Avg Risk", thickness=14),
                ),
                text=[f"Avg Risk {r:.1f}" for r in agg["avg_risk"].fillna(0.0)],
                textposition="auto",
                hovertemplate="%{y}<br>Txns: %{x}<br>%{text}<extra></extra>",
            )
        )
    fig.update_xaxes(title="Transactions")
    fig.update_yaxes(title="")
    return _apply_fintech_layout(
        fig, palette, title="Merchant Category Activity & Average Risk", height=280, show_legend=False
    )


def build_live_risk_timeline(transactions: list[dict[str, Any]], palette: dict[str, str]) -> go.Figure:
    df = pd.DataFrame(transactions)
    fig = go.Figure()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
        df = df.sort_values("timestamp")
        df["Risk Tier"] = df["risk_category"]
        fig = px.scatter(
            df,
            x="timestamp",
            y="risk_score",
            size="amount",
            size_max=28,
            color="Risk Tier",
            hover_data=["transaction_id", "customer_id", "amount", "payment_method", "location"],
            color_discrete_map={
                "Low Risk": palette["low"],
                "Medium Risk": palette["medium"],
                "High Risk": palette["high"],
            },
            category_orders={"Risk Tier": ["Low Risk", "Medium Risk", "High Risk"]},
        )
        fig.add_hline(
            y=70,
            line_dash="dash",
            line_color=palette["high"],
            annotation_text="High Risk (70)",
            annotation_position="top left",
            annotation_font_color=palette["high"],
        )
        fig.add_hline(
            y=30,
            line_dash="dot",
            line_color=palette["medium"],
            annotation_text="Medium Risk (30)",
            annotation_position="top left",
            annotation_font_color=palette["medium"],
        )
    fig.update_xaxes(title="Transaction Time (UTC)")
    fig.update_yaxes(title="Risk Score (0–100)", range=[0, 108])
    return _apply_fintech_layout(fig, palette, title="Live Transaction Risk Timeline", height=290)


def build_shap_local_chart(
    contributions: list[dict[str, Any]], palette: dict[str, str], top_n: int = 10
) -> go.Figure:
    top = list(reversed(contributions[:top_n]))
    labels = [item.get("label", item["feature"]) for item in top]
    vals = [float(item["shap_value"]) for item in top]
    colors = [palette["high"] if v >= 0 else palette["low"] for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in vals],
            textposition="auto",
            hovertemplate="%{y}<br>SHAP: %{x:+.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="SHAP Contribution (+ raises risk, − lowers risk)")
    return _apply_fintech_layout(
        fig,
        palette,
        title="Local SHAP Feature Contributions",
        height=max(260, 28 * len(top) + 84),
        show_legend=False,
    )


def build_global_shap_chart(
    features: list[dict[str, Any]], palette: dict[str, str], top_n: int = 15
) -> go.Figure:
    df_g = pd.DataFrame(features[:top_n]).iloc[::-1] if features else pd.DataFrame()
    fig = go.Figure()
    if not df_g.empty:
        fig = px.bar(
            df_g,
            x="mean_abs_shap",
            y="label",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale=[[0.0, palette["surface_alt"]], [1.0, palette["accent"]]],
        )
        fig.update_coloraxes(colorbar_title="|SHAP|", colorbar_thickness=10)
    fig.update_xaxes(title="Mean |SHAP Value|")
    fig.update_yaxes(title="")
    return _apply_fintech_layout(
        fig,
        palette,
        title="Global Feature Importance (Mean |SHAP|)",
        height=355,
        show_legend=False,
    )


def build_shap_direction_chart(
    features: list[dict[str, Any]], palette: dict[str, str], top_n: int = 12
) -> go.Figure:
    subset = list(reversed(features[:top_n]))
    fig = go.Figure()
    if subset:
        vals = [float(item.get("mean_signed_shap", 0.0)) for item in subset]
        labels = [item.get("label", item["feature"]) for item in subset]
        colors = [palette["high"] if v >= 0 else palette["low"] for v in vals]
        fig.add_trace(
            go.Bar(
                x=vals,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.4f}" for v in vals],
                textposition="auto",
                hovertemplate="%{y}<br>Mean Signed SHAP: %{x:+.4f}<extra></extra>",
            )
        )
    fig.update_xaxes(title="Mean Signed SHAP Value")
    return _apply_fintech_layout(
        fig,
        palette,
        title="Average Signed Feature Impact Direction",
        height=355,
        show_legend=False,
    )


def build_confusion_matrix_chart(
    cm: dict[str, int], palette: dict[str, str], title: str
) -> go.Figure:
    z = [
        [cm.get("tn", 0), cm.get("fp", 0)],
        [cm.get("fn", 0), cm.get("tp", 0)],
    ]
    text = [
        [f"TN: {z[0][0]:,}", f"FP: {z[0][1]:,}"],
        [f"FN: {z[1][0]:,}", f"TP: {z[1][1]:,}"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted Genuine (0)", "Predicted Fraud (1)"],
            y=["Actual Genuine (0)", "Actual Fraud (1)"],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=13, family="Inter, sans-serif"),
            colorscale=[[0.0, palette["surface_alt"]], [1.0, palette["accent"]]],
            showscale=True,
            colorbar=dict(thickness=12),
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_fintech_layout(fig, palette, title=title, height=295, show_legend=False)


def build_precision_recall_comparison_chart(
    models: list[dict[str, Any]], palette: dict[str, str]
) -> go.Figure:
    rows = []
    for m in models:
        tm = m.get("test_metrics") or {}
        if tm:
            rows.append(
                {
                    "Model": f"{m['model_name']} ({(m.get('model_version') or '')[-6:]})",
                    "Precision": tm.get("precision", 0.0),
                    "Recall": tm.get("recall", 0.0),
                    "F1 Score": tm.get("f1_score", 0.0),
                    "PR-AUC": tm.get("pr_auc", 0.0),
                }
            )
    df = pd.DataFrame(rows)
    fig = go.Figure()
    if not df.empty:
        fig = px.bar(
            df,
            x="Model",
            y=["Precision", "Recall", "F1 Score", "PR-AUC"],
            barmode="group",
            color_discrete_sequence=[palette["accent"], palette["low"], palette["medium"], palette["high"]],
        )
    fig.update_xaxes(title="")
    fig.update_yaxes(title="Score (0.0–1.0)", range=[0, 1.1])
    return _apply_fintech_layout(
        fig, palette, title="Precision, Recall, F1 & PR-AUC Comparison", height=300
    )


def build_pr_curves_chart(models: list[dict[str, Any]], palette: dict[str, str]) -> go.Figure:
    fig = go.Figure()
    for m in models:
        curves = (m.get("test_metrics") or {}).get("curves", {}).get("pr")
        if curves:
            fig.add_trace(
                go.Scatter(
                    x=curves["recall"],
                    y=curves["precision"],
                    mode="lines",
                    line=dict(width=2.1),
                    name=f"{m['model_name']} ({m['test_metrics']['pr_auc']:.3f})",
                )
            )
    fig.update_xaxes(title="Recall", range=[0, 1.02])
    fig.update_yaxes(title="Precision", range=[0, 1.04])
    return _apply_fintech_layout(fig, palette, title="Precision-Recall Curves (Test Split)", height=300)


def build_roc_curves_chart(models: list[dict[str, Any]], palette: dict[str, str]) -> go.Figure:
    fig = go.Figure()
    for m in models:
        curves = (m.get("test_metrics") or {}).get("curves", {}).get("roc")
        if curves:
            fig.add_trace(
                go.Scatter(
                    x=curves["fpr"],
                    y=curves["tpr"],
                    mode="lines",
                    line=dict(width=2.1),
                    name=f"{m['model_name']} ({m['test_metrics']['roc_auc']:.3f})",
                )
            )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color=palette["muted"], width=1.4),
        )
    )
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate (Recall)")
    return _apply_fintech_layout(fig, palette, title="ROC Curves (Test Split)", height=300)


def build_customer_spending_trajectory(
    transactions: list[dict[str, Any]],
    avg_amount: float | None,
    palette: dict[str, str],
    title: str,
) -> go.Figure:
    df = pd.DataFrame(transactions)
    fig = go.Figure()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
        df = df.sort_values("timestamp")
        fig = px.line(
            df,
            x="timestamp",
            y="amount",
            markers=True,
            hover_data=["transaction_id", "risk_score", "device_info", "location"],
            color_discrete_sequence=[palette["accent"]],
        )
        fig.update_traces(line=dict(width=2.3), marker=dict(size=7))
        if avg_amount is not None:
            fig.add_hline(
                y=avg_amount,
                line_dash="dash",
                line_color=palette["medium"],
                annotation_text=f"Avg (${avg_amount:,.2f})",
                annotation_font_color=palette["medium"],
            )
    fig.update_xaxes(title="Date (UTC)")
    fig.update_yaxes(title="Amount ($ USD)")
    return _apply_fintech_layout(fig, palette, title=title, height=280, show_legend=False)


def build_drift_psi_chart(features: list[dict[str, Any]], palette: dict[str, str]) -> go.Figure:
    df_d = pd.DataFrame(features[:12]) if features else pd.DataFrame()
    fig = go.Figure()
    if not df_d.empty:
        df_d = df_d.copy()
        df_d["Status"] = df_d["status"]
        fig = px.bar(
            df_d,
            x="psi",
            y="feature",
            orientation="h",
            color="Status",
            color_discrete_map={
                "OK": palette["low"],
                "WARNING": palette["medium"],
                "DRIFT_DETECTED": palette["high"],
            },
        )
        fig.add_vline(
            x=0.10,
            line_dash="dot",
            line_color=palette["medium"],
            annotation_text="Warn 0.10",
            annotation_font_color=palette["medium"],
        )
        fig.add_vline(
            x=0.25,
            line_dash="dash",
            line_color=palette["high"],
            annotation_text="Drift 0.25",
            annotation_font_color=palette["high"],
        )
    fig.update_xaxes(title="Population Stability Index (PSI)")
    fig.update_yaxes(title="")
    return _apply_fintech_layout(fig, palette, title="Population Stability Index (PSI) by Feature", height=305)


def build_prediction_distribution_chart(
    prob_histogram: list[dict[str, Any]], palette: dict[str, str]
) -> go.Figure:
    df = pd.DataFrame(prob_histogram)
    fig = go.Figure()
    if not df.empty:
        fig.add_trace(
            go.Bar(
                x=df["bin_label"],
                y=df["count"],
                name="Scored Transactions",
                marker_color=palette["accent"],
                text=[f"{int(c)} ({s * 100:.0f}%)" for c, s in zip(df["count"], df["share"], strict=True)],
                textposition="auto",
            )
        )
    fig.update_xaxes(title="Calibrated Fraud Probability Bin")
    fig.update_yaxes(title="Prediction Count")
    return _apply_fintech_layout(
        fig, palette, title="Live Prediction Probability Distribution", height=285, show_legend=False
    )


def build_latency_percentiles_chart(
    latency_telemetry: dict[str, Any], palette: dict[str, str]
) -> go.Figure:
    api_lat = latency_telemetry.get("api_latency_ms") or {}
    inf_lat = latency_telemetry.get("inference_latency_ms") or {}
    percentiles = [("avg_ms", "Mean"), ("p50_ms", "P50"), ("p95_ms", "P95"), ("p99_ms", "P99"), ("max_ms", "Max")]

    fig = go.Figure()
    labels = [label for _, label in percentiles]
    api_vals = [float(api_lat.get(k) or 0.0) for k, _ in percentiles]
    inf_vals = [float(inf_lat.get(k) or 0.0) for k, _ in percentiles]

    fig.add_trace(go.Bar(x=labels, y=api_vals, name="End-to-End API (ms)", marker_color=palette["accent"]))
    fig.add_trace(go.Bar(x=labels, y=inf_vals, name="ML + SHAP Inference (ms)", marker_color=palette["low"]))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Percentile")
    fig.update_yaxes(title="Latency (ms)")
    return _apply_fintech_layout(fig, palette, title="API & ML Inference Latency (ms)", height=285)


def build_mlflow_comparison_chart(
    runs: list[dict[str, Any]], palette: dict[str, str], max_runs: int = 10
) -> go.Figure:
    rows = []
    for r in runs[:max_runs]:
        m = r.get("metrics") or {}
        pr = m.get("calibrated_test_pr_auc") or m.get("test_pr_auc")
        roc = m.get("calibrated_test_roc_auc") or m.get("test_roc_auc")
        f1 = m.get("calibrated_test_f1") or m.get("test_f1")
        if pr is not None:
            rows.append(
                {
                    "Run": f"{r.get('run_name', '')[:20]} ({r['run_id'][:6]})",
                    "PR-AUC": float(pr),
                    "ROC-AUC": float(roc or 0.0),
                    "F1 Score": float(f1 or 0.0),
                }
            )
    df = pd.DataFrame(rows)
    fig = go.Figure()
    if not df.empty:
        fig = px.bar(
            df,
            x="Run",
            y=["PR-AUC", "ROC-AUC", "F1 Score"],
            barmode="group",
            color_discrete_sequence=[palette["high"], palette["accent"], palette["low"]],
        )
    fig.update_xaxes(title="", tickangle=-25)
    fig.update_yaxes(title="Metric Value", range=[0, 1.1])
    fig = _apply_fintech_layout(fig, palette, title="MLflow Tracked Runs Metric Comparison", height=325)
    fig.update_layout(margin=dict(b=78))
    return fig
