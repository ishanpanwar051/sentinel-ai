"""Matplotlib & SHAP visualization generators (summary plots, waterfall plots, contribution charts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ml.explainability.shap_explainer import FEATURE_HUMAN_LABELS, _extract_positive_class_shap


def save_shap_summary_plots(
    explainer: Any,
    X_sample: np.ndarray,
    feature_names: list[str],
    output_dir: Path,
    max_samples: int = 300,
) -> list[str]:
    """Generate CPU-friendly SHAP beeswarm summary plot and global mean |SHAP| bar chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    subset = np.asarray(X_sample[: min(max_samples, len(X_sample))], dtype=np.float64)
    raw_shap = explainer.shap_values(subset)
    shap_arr, _ = _extract_positive_class_shap(raw_shap, explainer.expected_value)
    labels = [FEATURE_HUMAN_LABELS.get(f, f) for f in feature_names]
    df_disp = pd.DataFrame(subset, columns=labels)

    saved: list[str] = []

    # 1. SHAP Beeswarm Summary Plot
    plt.figure(figsize=(10, 6.2))
    shap.summary_plot(shap_arr, df_disp, max_display=15, show=False)
    plt.title("SHAP Summary Plot (Positive Fraud Class Attribution)", pad=12)
    plt.tight_layout()
    p_bee = output_dir / "shap_summary_beeswarm.png"
    plt.savefig(p_bee, dpi=130, bbox_inches="tight")
    plt.close("all")
    saved.append(str(p_bee))

    # 2. Global Mean |SHAP| Importance Bar Chart
    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    order = np.argsort(mean_abs)[-15:]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.barh([labels[i] for i in order], mean_abs[order], color="#2563EB")
    ax.set_xlabel("Mean |SHAP Value| (Average Impact Magnitude)")
    ax.set_title("Global SHAP Feature Importance (Top 15 Risk Drivers)")
    fig.tight_layout()
    p_bar = output_dir / "shap_global_importance.png"
    fig.savefig(p_bar, dpi=130)
    plt.close(fig)
    saved.append(str(p_bar))

    return saved


def save_shap_waterfall_plot(
    explainer: Any,
    X_row: np.ndarray,
    feature_names: list[str],
    raw_features: dict[str, Any],
    output_path: Path,
    title: str = "Local SHAP Waterfall Explanation",
    max_display: int = 12,
) -> str:
    """Generate a SHAP waterfall plot for an individual transaction."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_2d = np.asarray(X_row, dtype=np.float64).reshape(1, -1)
    raw_shap = explainer.shap_values(row_2d)
    shap_arr, base_val = _extract_positive_class_shap(raw_shap, explainer.expected_value)
    row_shap = shap_arr[0]

    labels = [FEATURE_HUMAN_LABELS.get(f, f) for f in feature_names]
    raw_vals = np.array(
        [
            float(raw_features[f]) if isinstance(raw_features.get(f), (int, float)) else 0.0
            for f in feature_names
        ],
        dtype=np.float64,
    )

    exp = shap.Explanation(
        values=row_shap,
        base_values=base_val,
        data=raw_vals,
        feature_names=labels,
    )
    plt.figure(figsize=(10, 5.8))
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    plt.title(title, pad=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close("all")
    return str(output_path)


def save_feature_contribution_chart(
    shap_explanation: dict[str, Any],
    output_path: Path,
    title: str = "Positive vs Negative SHAP Feature Contributions",
    top_n: int = 12,
) -> str:
    """Render a clean signed horizontal contribution chart separating positive & negative drivers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    contribs = list(reversed(shap_explanation.get("all_contributions", [])[:top_n]))
    labels = [c.get("label", c["feature"]) for c in contribs]
    vals = [float(c["shap_value"]) for c in contribs]
    colors = ["#DC2626" if v >= 0 else "#059669" for v in vals]

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.36 * len(contribs) + 1.5)))
    ax.barh(labels, vals, color=colors)
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    ax.set_xlabel("SHAP Contribution (+ increases fraud risk, - decreases risk)")
    ax.set_title(title)
    for idx, v in enumerate(vals):
        ax.text(
            v + (0.004 if v >= 0 else -0.004),
            idx,
            f"{v:+.3f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8.5,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return str(output_path)
