"""
Exploratory Data Analysis engine generating statistical summaries, correlation matrices,
suspicious pattern findings, Matplotlib/Seaborn charts, and JSON/Markdown EDA reports.

IMPORTANT: Computed strictly from actual loaded records; never fabricates metrics or distributions.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.data.schemas import DatasetMetadata
from ml.data.validation import ValidationReport


def _detect_amount_and_time_columns(df: pd.DataFrame, default_amount: str | None) -> tuple[str | None, str | None]:
    amount_col = default_amount
    if not amount_col or amount_col not in df.columns:
        for cand in ("amount", "Amount", "TransactionAmt"):
            if cand in df.columns:
                amount_col = cand
                break
        else:
            amount_col = None

    time_col: str | None = None
    for cand in ("timestamp", "Time", "TransactionDT"):
        if cand in df.columns:
            time_col = cand
            break
    return amount_col, time_col


def _compute_hourly_distribution(
    df: pd.DataFrame, target_col: str, time_col: str | None
) -> list[dict[str, Any]]:
    if not time_col or time_col not in df.columns or target_col not in df.columns:
        return []

    if time_col == "timestamp":
        ts = pd.to_datetime(df[time_col], errors="coerce", utc=True)
        valid = df.loc[ts.notna()].copy()
        valid["_hour"] = ts.loc[ts.notna()].dt.hour
    else:
        secs = pd.to_numeric(df[time_col], errors="coerce")
        valid = df.loc[secs.notna()].copy()
        valid["_hour"] = ((secs.loc[secs.notna()] // 3600) % 24).astype(int)

    if valid.empty:
        return []

    h_grp = valid.groupby("_hour")[target_col].agg(total="count", fraud="sum").reset_index()
    return [
        {
            "hour": int(row["_hour"]),
            "total_count": int(row["total"]),
            "fraud_count": int(row["fraud"]),
            "fraud_rate": round(float(row["fraud"] / max(int(row["total"]), 1)), 5),
        }
        for row in h_grp.to_dict(orient="records")
    ]


def _compute_categorical_breakdowns(df: pd.DataFrame, target_col: str) -> dict[str, list[dict[str, Any]]]:
    candidate_cats = [
        "payment_method",
        "merchant_category",
        "device_type",
        "ProductCD",
        "DeviceType",
        "card4",
        "card6",
        "P_emaildomain",
    ]
    breakdowns: dict[str, list[dict[str, Any]]] = {}
    for col in candidate_cats:
        if col not in df.columns:
            continue
        series = df[col].fillna("MISSING").astype(str)
        grp = (
            pd.DataFrame({col: series, target_col: df[target_col]})
            .groupby(col)[target_col]
            .agg(total="count", fraud="sum")
            .reset_index()
            .sort_values(["fraud", "total"], ascending=[False, False])
            .head(10)
        )
        breakdowns[col] = [
            {
                "category": str(row[col]),
                "total_count": int(row["total"]),
                "fraud_count": int(row["fraud"]),
                "fraud_rate": round(float(row["fraud"] / max(int(row["total"]), 1)), 5),
            }
            for row in grp.to_dict(orient="records")
        ]
    return breakdowns


def generate_eda_summary(
    df: pd.DataFrame,
    target_col: str,
    dataset_name: str,
    is_synthetic: bool,
    amount_col: str | None = "amount",
) -> dict[str, Any]:
    """Compute statistical summaries, missingness, duplicates, correlations, and fraud patterns."""
    total_rows = int(len(df))
    fraud_count = int((df[target_col] == 1).sum()) if target_col in df.columns else 0
    genuine_count = int((df[target_col] == 0).sum()) if target_col in df.columns else 0
    fraud_rate = float(fraud_count / total_rows) if total_rows > 0 else 0.0

    dup_rows = int(df.duplicated().sum()) if not df.empty else 0
    resolved_amt_col, time_col = _detect_amount_and_time_columns(df, amount_col)

    missing_summary: dict[str, Any] = {}
    for col, cnt in df.isna().sum().items():
        c_int = int(cnt)
        if c_int > 0:
            col_entry: dict[str, Any] = {
                "missing_count": c_int,
                "missing_pct": round(float(c_int / max(total_rows, 1) * 100.0), 3),
            }
            if target_col in df.columns and fraud_count > 0 and genuine_count > 0:
                col_entry["fraud_missing_pct"] = round(
                    float(df.loc[df[target_col] == 1, col].isna().mean() * 100.0), 3
                )
                col_entry["genuine_missing_pct"] = round(
                    float(df.loc[df[target_col] == 0, col].isna().mean() * 100.0), 3
                )
            missing_summary[str(col)] = col_entry

    amount_stats: dict[str, Any] = {}
    if resolved_amt_col and resolved_amt_col in df.columns:
        amt = pd.to_numeric(df[resolved_amt_col], errors="coerce").dropna()
        if not amt.empty:
            q1, q3 = np.quantile(amt, [0.25, 0.75])
            iqr = max(float(q3 - q1), 0.0)
            upper_fence = q3 + 1.5 * iqr
            iqr_outliers = int((amt > upper_fence).sum())
            fraud_amt = pd.to_numeric(
                df.loc[df[target_col] == 1, resolved_amt_col], errors="coerce"
            ).dropna()
            genuine_amt = pd.to_numeric(
                df.loc[df[target_col] == 0, resolved_amt_col], errors="coerce"
            ).dropna()
            amount_stats = {
                "column": resolved_amt_col,
                "overall_mean": round(float(amt.mean()), 2),
                "overall_std": round(float(amt.std()), 2),
                "overall_min": round(float(amt.min()), 2),
                "overall_q25": round(float(q1), 2),
                "overall_median": round(float(amt.median()), 2),
                "overall_q75": round(float(q3), 2),
                "overall_p95": round(float(np.quantile(amt, 0.95)), 2),
                "overall_p99": round(float(np.quantile(amt, 0.99)), 2),
                "overall_max": round(float(amt.max()), 2),
                "skewness": round(float(amt.skew()), 3),
                "iqr_outlier_count": iqr_outliers,
                "iqr_outlier_pct": round(float(iqr_outliers / max(len(amt), 1) * 100.0), 3),
                "fraud_mean": round(float(fraud_amt.mean()), 2) if not fraud_amt.empty else None,
                "fraud_median": round(float(fraud_amt.median()), 2) if not fraud_amt.empty else None,
                "fraud_p95": round(float(np.quantile(fraud_amt, 0.95)), 2) if not fraud_amt.empty else None,
                "genuine_mean": round(float(genuine_amt.mean()), 2) if not genuine_amt.empty else None,
                "genuine_median": round(float(genuine_amt.median()), 2) if not genuine_amt.empty else None,
            }

    # Numeric statistical summary (capped to 35 columns for 8GB RAM & compact report readability)
    numeric_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in (target_col, "TransactionID")
    ][:35]
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        numeric_stats[str(col)] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4) if len(s) > 1 else 0.0,
            "min": round(float(s.min()), 4),
            "median": round(float(s.median()), 4),
            "max": round(float(s.max()), 4),
        }

    # Correlation analysis against target
    target_corrs: list[dict[str, Any]] = []
    corr_matrix_dict: dict[str, dict[str, float]] = {}
    if target_col in df.columns and numeric_cols:
        sub = df[numeric_cols + [target_col]].copy()
        corr_series = (
            sub.corr(numeric_only=True)[target_col]
            .drop(labels=[target_col], errors="ignore")
            .dropna()
        )
        sorted_corrs = corr_series.reindex(
            corr_series.abs().sort_values(ascending=False).index
        )
        for feat, val in sorted_corrs.head(15).items():
            target_corrs.append(
                {
                    "feature": str(feat),
                    "correlation_with_target": round(float(val), 5),
                    "abs_correlation": round(float(abs(val)), 5),
                }
            )
        top_feats = [str(f) for f in sorted_corrs.head(10).index] + [target_col]
        mat = sub[top_feats].corr(numeric_only=True).round(4)
        corr_matrix_dict = {
            str(r): {str(c): float(mat.loc[r, c]) for c in mat.columns} for r in mat.index
        }

    cat_breakdowns = _compute_categorical_breakdowns(df, target_col)
    hourly_distribution = _compute_hourly_distribution(df, target_col, time_col)
    payment_breakdown = cat_breakdowns.get("payment_method", [])

    # Suspicious transaction patterns derived from actual data
    suspicious_patterns: list[str] = []
    if hourly_distribution:
        peak_hr = max(hourly_distribution, key=lambda h: h["fraud_rate"])
        if peak_hr["fraud_rate"] > fraud_rate * 1.25 and peak_hr["fraud_count"] >= 2:
            suspicious_patterns.append(
                f"Elevated fraud concentration at hour {peak_hr['hour']:02d}:00 "
                f"({peak_hr['fraud_rate']:.2%} vs {fraud_rate:.2%} overall baseline)."
            )
    if amount_stats and amount_stats.get("fraud_mean") and amount_stats.get("genuine_mean"):
        ratio = amount_stats["fraud_mean"] / max(amount_stats["genuine_mean"], 0.01)
        if ratio >= 1.3:
            suspicious_patterns.append(
                f"Higher average transaction amount in fraud (${amount_stats['fraud_mean']:,.2f} vs "
                f"${amount_stats['genuine_mean']:,.2f} genuine, {ratio:.2f}x)."
            )
    for col_name, items in cat_breakdowns.items():
        if items:
            top_cat = max(items, key=lambda x: x["fraud_rate"] if x["total_count"] >= 15 else 0.0)
            if top_cat["total_count"] >= 15 and top_cat["fraud_rate"] > fraud_rate * 1.5:
                suspicious_patterns.append(
                    f"Elevated fraud rate in {col_name}='{top_cat['category']}' "
                    f"({top_cat['fraud_rate']:.2%}, {top_cat['fraud_count']}/{top_cat['total_count']} txns)."
                )
    if target_corrs:
        top3 = ", ".join(
            f"{c['feature']} ({c['correlation_with_target']:+.3f})" for c in target_corrs[:3]
        )
        suspicious_patterns.append(f"Strongest linear target correlations: {top3}.")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "is_synthetic": is_synthetic,
        "total_rows": total_rows,
        "column_count": int(df.shape[1]),
        "duplicate_summary": {
            "exact_duplicate_rows": dup_rows,
            "duplicate_pct": round(float(dup_rows / max(total_rows, 1) * 100.0), 4),
        },
        "fraud_count": fraud_count,
        "genuine_count": genuine_count,
        "fraud_rate": round(fraud_rate, 6),
        "imbalance_ratio": round(float(genuine_count / max(fraud_count, 1)), 2),
        "missing_values": missing_summary,
        "amount_statistics": amount_stats,
        "numeric_statistics": numeric_stats,
        "target_correlations": target_corrs,
        "correlation_matrix": corr_matrix_dict,
        "categorical_breakdowns": cat_breakdowns,
        "payment_method_breakdown": payment_breakdown,
        "hourly_distribution": hourly_distribution,
        "suspicious_patterns": suspicious_patterns,
    }


def generate_eda_charts(
    df: pd.DataFrame,
    summary: dict[str, Any],
    target_col: str,
    output_dir: Path,
) -> list[str]:
    """Render and save Matplotlib/Seaborn EDA charts without modifying source data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_files: list[str] = []
    title_prefix = f"{summary['dataset_name']} ({'Synthetic Demo' if summary['is_synthetic'] else 'Public CSV'})"

    # 1. Class Imbalance Chart
    fig, ax = plt.subplots(figsize=(7, 4.2))
    counts = [summary["genuine_count"], summary["fraud_count"]]
    labels = ["Genuine (0)", "Fraud (1)"]
    bars = ax.bar(labels, counts, color=["#2563EB", "#DC2626"], width=0.55)
    ax.set_title(f"{title_prefix}\nClass Imbalance (Fraud Rate: {summary['fraud_rate']:.3%})")
    ax.set_ylabel("Transaction Count")
    for bar, cnt in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{cnt:,}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig.tight_layout()
    p1 = output_dir / "01_class_imbalance.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved_files.append(p1.name)

    # 2. Transaction Amount Distribution
    amt_col = (summary.get("amount_statistics") or {}).get("column")
    if amt_col and amt_col in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        plot_df = df[[amt_col, target_col]].dropna().copy()
        plot_df["log_amount"] = np.log1p(np.maximum(plot_df[amt_col], 0.0))
        plot_df["ClassLabel"] = plot_df[target_col].map({0: "Genuine", 1: "Fraud"})

        sns.kdeplot(
            data=plot_df,
            x="log_amount",
            hue="ClassLabel",
            common_norm=False,
            fill=True,
            palette={"Genuine": "#2563EB", "Fraud": "#DC2626"},
            ax=axes[0],
        )
        axes[0].set_title("Log1p Transaction Amount Density")
        axes[0].set_xlabel(f"log1p({amt_col})")

        sns.boxplot(
            data=plot_df,
            x="ClassLabel",
            y="log_amount",
            hue="ClassLabel",
            legend=False,
            palette={"Genuine": "#2563EB", "Fraud": "#DC2626"},
            ax=axes[1],
        )
        axes[1].set_title("Log1p Amount Quartiles by Class")
        axes[1].set_xlabel("")
        axes[1].set_ylabel(f"log1p({amt_col})")
        fig.suptitle(f"{title_prefix} — Amount Distribution", y=1.02)
        fig.tight_layout()
        p2 = output_dir / "02_amount_distribution.png"
        fig.savefig(p2, dpi=140, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(p2.name)

    # 3. Fraud Patterns (Hourly Rate + Categorical Risk if present)
    hourly = summary.get("hourly_distribution", [])
    cats = summary.get("categorical_breakdowns", {})
    if hourly:
        fig, axes = plt.subplots(1, 2 if cats else 1, figsize=(11.5 if cats else 7, 4.3))
        ax_hr = axes[0] if cats else axes
        h_df = pd.DataFrame(hourly)
        ax_hr.plot(h_df["hour"], h_df["fraud_rate"] * 100.0, marker="o", color="#DC2626", linewidth=2)
        ax_hr.axhline(summary["fraud_rate"] * 100.0, linestyle="--", color="#64748B", label="Overall Rate")
        ax_hr.set_title("Hourly Fraud Rate (%)")
        ax_hr.set_xlabel("Hour (mod 24)")
        ax_hr.set_ylabel("Fraud Rate (%)")
        ax_hr.legend()

        if cats:
            first_cat_col = next(iter(cats.keys()))
            c_df = pd.DataFrame(cats[first_cat_col])
            sns.barplot(
                data=c_df,
                y="category",
                x=c_df["fraud_rate"] * 100.0,
                color="#F59E0B",
                ax=axes[1],
            )
            axes[1].set_title(f"Fraud Rate (%) by {first_cat_col}")
            axes[1].set_xlabel("Fraud Rate (%)")
            axes[1].set_ylabel(first_cat_col)

        fig.suptitle(f"{title_prefix} — Suspicious Patterns", y=1.02)
        fig.tight_layout()
        p3 = output_dir / "03_fraud_patterns.png"
        fig.savefig(p3, dpi=140, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(p3.name)

    # 4. Correlation Matrix Heatmap
    corr_dict = summary.get("correlation_matrix", {})
    if corr_dict:
        corr_df = pd.DataFrame(corr_dict)
        fig, ax = plt.subplots(figsize=(8.8, 7.0))
        sns.heatmap(
            corr_df,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0.0,
            square=True,
            linewidths=0.4,
            ax=ax,
        )
        ax.set_title(f"{title_prefix} — Top Target-Correlated Feature Matrix")
        fig.tight_layout()
        p4 = output_dir / "04_correlation_matrix.png"
        fig.savefig(p4, dpi=140)
        plt.close(fig)
        saved_files.append(p4.name)

    # 5. Missing Values Chart (if any missing values exist)
    missing = summary.get("missing_values", {})
    if missing:
        miss_rows = sorted(
            [{"column": k, "missing_pct": v["missing_pct"]} for k, v in missing.items()],
            key=lambda x: x["missing_pct"],
            reverse=True,
        )[:15]
        m_df = pd.DataFrame(miss_rows)
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.35 * len(m_df) + 1.5)))
        sns.barplot(data=m_df, y="column", x="missing_pct", color="#6366F1", ax=ax)
        ax.set_title(f"{title_prefix} — Missing Value Rate (%)")
        ax.set_xlabel("Missing (%)")
        ax.set_ylabel("Column")
        fig.tight_layout()
        p5 = output_dir / "05_missing_values.png"
        fig.savefig(p5, dpi=140)
        plt.close(fig)
        saved_files.append(p5.name)

    return saved_files


def format_eda_markdown_report(
    metadata: DatasetMetadata,
    validation_report: ValidationReport,
    summary: dict[str, Any],
    chart_files: list[str],
) -> str:
    """Format a human-readable Markdown EDA report strictly reflecting observed outputs."""
    provenance_badge = "SYNTHETIC DEMO FALLBACK" if metadata.is_synthetic else "PUBLIC CSV DATASET"
    lines = [
        f"# EDA Report: {metadata.dataset_name}",
        "",
        f"- **Provenance:** `{provenance_badge}` (`{metadata.dataset_source}`)",
        f"- **Generated At:** `{summary['generated_at']}`",
        f"- **Schema Valid:** `{validation_report.is_valid}`",
        f"- **Notes:** {metadata.notes}",
        "",
        "## 1. Dataset Overview & Integrity",
        "",
        f"- **Total Rows:** `{summary['total_rows']:,}` | **Columns:** `{summary['column_count']}`",
        f"- **Exact Duplicate Rows:** `{summary['duplicate_summary']['exact_duplicate_rows']:,}` (`{summary['duplicate_summary']['duplicate_pct']}%`)",
        f"- **Primary Key Duplicates:** `{validation_report.primary_key_duplicates:,}`",
        f"- **In-Memory Size:** `{validation_report.memory_usage_mb:.2f} MB`",
        f"- **Genuine Count:** `{summary['genuine_count']:,}` | **Fraud Count:** `{summary['fraud_count']:,}`",
        f"- **Fraud Rate:** `{summary['fraud_rate']:.4%}` | **Imbalance Ratio:** `{summary['imbalance_ratio']}:1`",
        "",
    ]

    if validation_report.warnings:
        lines.append("### Validation Warnings")
        for w in validation_report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    if summary["missing_values"]:
        lines.extend(
            [
                "## 2. Missing Value Analysis",
                "",
                "| Column | Missing Count | Missing % | Fraud Missing % | Genuine Missing % |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for col, mv in sorted(
            summary["missing_values"].items(), key=lambda x: x[1]["missing_pct"], reverse=True
        )[:20]:
            lines.append(
                f"| `{col}` | {mv['missing_count']:,} | {mv['missing_pct']:.3f}% | "
                f"{mv.get('fraud_missing_pct', 'N/A')} | {mv.get('genuine_missing_pct', 'N/A')} |"
            )
        lines.append("")
    else:
        lines.extend(["## 2. Missing Value Analysis", "", "No missing values detected.", ""])

    amt = summary.get("amount_statistics", {})
    if amt:
        lines.extend(
            [
                "## 3. Transaction Amount Distribution",
                "",
                f"- **Overall Mean / Median:** `${amt['overall_mean']:,.2f}` / `${amt['overall_median']:,.2f}` (Skewness: `{amt['skewness']}`)",
                f"- **Percentiles (Q25 / Q75 / P95 / P99 / Max):** `${amt['overall_q25']:,.2f}` / `${amt['overall_q75']:,.2f}` / `${amt['overall_p95']:,.2f}` / `${amt['overall_p99']:,.2f}` / `${amt['overall_max']:,.2f}`",
                f"- **IQR Outliers:** `{amt['iqr_outlier_count']:,}` (`{amt['iqr_outlier_pct']:.2f}%`)",
                f"- **Fraud Mean / Median:** `${amt['fraud_mean']:,.2f}` / `${amt['fraud_median']:,.2f}`",
                f"- **Genuine Mean / Median:** `${amt['genuine_mean']:,.2f}` / `${amt['genuine_median']:,.2f}`",
                "",
            ]
        )

    lines.extend(["## 4. Suspicious Transaction Patterns", ""])
    if summary["suspicious_patterns"]:
        for pat in summary["suspicious_patterns"]:
            lines.append(f"- {pat}")
    else:
        lines.append("- No significant pattern spikes detected.")
    lines.append("")

    if summary["target_correlations"]:
        lines.extend(
            [
                "## 5. Top Target Correlations",
                "",
                "| Feature | Correlation with Target |",
                "| :--- | ---: |",
            ]
        )
        for c in summary["target_correlations"][:12]:
            lines.append(f"| `{c['feature']}` | `{c['correlation_with_target']:+.5f}` |")
        lines.append("")

    lines.extend(["## 6. Generated Charts", ""])
    for fname in chart_files:
        lines.append(f"- `{fname}`")
        lines.append(f"![{fname}]({fname})")
    lines.append("")
    return "\n".join(lines)


def run_eda_and_save_reports(
    df: pd.DataFrame,
    metadata: DatasetMetadata,
    validation_report: ValidationReport,
    output_dir: Path,
) -> dict[str, Any]:
    """Execute complete EDA, generate Matplotlib/Seaborn charts, and persist JSON + Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = generate_eda_summary(
        df=df,
        target_col=metadata.target_column,
        dataset_name=metadata.dataset_name,
        is_synthetic=metadata.is_synthetic,
    )
    chart_files = generate_eda_charts(
        df=df,
        summary=summary,
        target_col=metadata.target_column,
        output_dir=output_dir,
    )
    summary["validation_report"] = validation_report.to_dict()
    summary["chart_files"] = chart_files
    summary["unavailable_operational_fields"] = metadata.unavailable_operational_fields

    json_path = output_dir / "eda_summary.json"
    md_path = output_dir / "eda_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(
        format_eda_markdown_report(metadata, validation_report, summary, chart_files),
        encoding="utf-8",
    )
    return {
        "summary": summary,
        "json_path": str(json_path),
        "markdown_path": str(md_path),
        "chart_paths": [str(output_dir / f) for f in chart_files],
    }
