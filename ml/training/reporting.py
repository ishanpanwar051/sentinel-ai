"""
Temporal out-of-time validation and visual/Markdown model comparison reporting.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from ml.evaluation.metrics import compute_classification_metrics, find_optimal_f1_threshold

logger = logging.getLogger("sentinel.training.reporting")


def evaluate_temporal_expanding_validation(
    estimator: Any,
    X_train_val: np.ndarray,
    y_train_val: np.ndarray,
    n_folds: int = 3,
    is_supervised: bool = True,
) -> dict[str, Any]:
    """
    Evaluate out-of-time generalization using expanding chronological windows
    (train on prefix [0:t_k], evaluate strictly on future block [t_k:t_{k+1}]).
    """
    n = len(X_train_val)
    step = max(n // (n_folds + 1), 50)
    fold_results: list[dict[str, Any]] = []

    for k in range(1, n_folds + 1):
        tr_end = step * k
        va_end = min(step * (k + 1), n)
        if va_end <= tr_end:
            break
        X_tr, y_tr = X_train_val[:tr_end], y_train_val[:tr_end]
        X_va, y_va = X_train_val[tr_end:va_end], y_train_val[tr_end:va_end]
        if int((y_tr == 1).sum()) < 5 or int((y_va == 1).sum()) < 2:
            continue

        est = clone(estimator)
        if is_supervised:
            est.fit(X_tr, y_tr)
            va_probs = np.asarray(est.predict_proba(X_va)[:, 1], dtype=np.float64)
        else:
            est.fit(X_tr[y_tr == 0] if int((y_tr == 0).sum()) >= 20 else X_tr)
            raw = -np.asarray(est.decision_function(X_va), dtype=np.float64)
            lo, hi = float(np.quantile(raw, 0.01)), float(np.quantile(raw, 0.995))
            va_probs = np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

        thr = find_optimal_f1_threshold(y_va, va_probs, max_fpr=0.05)
        m = compute_classification_metrics(y_va, va_probs, threshold=thr, is_calibrated=False)
        fold_results.append(
            {
                "temporal_fold": k,
                "train_size": int(len(X_tr)),
                "future_val_size": int(len(X_va)),
                "future_positives": int((y_va == 1).sum()),
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
                "f1_score": m["f1_score"],
                "recall": m["recall"],
                "precision": m["precision"],
                "false_positive_rate": m["false_positive_rate"],
            }
        )

    if not fold_results:
        return {"folds": [], "mean_pr_auc": None, "mean_roc_auc": None, "mean_f1": None}

    return {
        "folds": fold_results,
        "mean_pr_auc": round(float(np.mean([f["pr_auc"] for f in fold_results])), 5),
        "mean_roc_auc": round(float(np.mean([f["roc_auc"] for f in fold_results])), 5),
        "mean_f1": round(float(np.mean([f["f1_score"] for f in fold_results])), 5),
    }


def generate_model_comparison_report(
    comparison_payload: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Generate Markdown report and optional Matplotlib/Seaborn comparison charts from real metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    models = comparison_payload.get("models", [])
    champion = comparison_payload.get("champion_model", "")
    ds_meta = comparison_payload.get("dataset_metadata", {})

    rows = []
    for m in models:
        tm = m["test_metrics"]
        rows.append(
            {
                "Model": m["model_name"],
                "Family": m["model_family"],
                "PR-AUC": tm["pr_auc"],
                "ROC-AUC": tm["roc_auc"],
                "F1 Score": tm["f1_score"],
                "Precision": tm["precision"],
                "Recall": tm["recall"],
                "FPR": tm["false_positive_rate"],
                "Train Time (s)": m.get("training_time_seconds", 0.0),
            }
        )
    df = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)

    chart_paths: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        sns.set_theme(style="whitegrid")

        # 1. PR-AUC, ROC-AUC, F1 Comparison Bar Chart
        fig, ax = plt.subplots(figsize=(10, 4.8))
        melted = df.melt(
            id_vars=["Model"],
            value_vars=["PR-AUC", "ROC-AUC", "F1 Score"],
            var_name="Metric",
            value_name="Score",
        )
        sns.barplot(
            data=melted,
            x="Model",
            y="Score",
            hue="Metric",
            palette=["#2563EB", "#10B981", "#F59E0B"],
            ax=ax,
        )
        ax.set_ylim(0.0, 1.08)
        ax.set_title("Model Comparison — Held-Out Test Metrics (Primary Selection: PR-AUC)")
        ax.tick_params(axis="x", rotation=18)
        fig.tight_layout()
        p_bar = output_dir / "model_comparison_metrics.png"
        fig.savefig(p_bar, dpi=140)
        plt.close(fig)
        chart_paths.append(str(p_bar))

        # 2. PR & ROC Curve Overlays + Training Time vs PR-AUC
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        for m in models:
            pr_curve = m["test_metrics"]["curves"]["pr"]
            axes[0].plot(
                pr_curve["recall"],
                pr_curve["precision"],
                label=f"{m['model_name']} ({m['test_metrics']['pr_auc']:.3f})",
                linewidth=2.0,
            )
        axes[0].set_title("Precision-Recall Curves (Held-Out Test)")
        axes[0].set_xlabel("Recall")
        axes[0].set_ylabel("Precision")
        axes[0].legend(fontsize=8)

        sns.scatterplot(
            data=df,
            x="Train Time (s)",
            y="PR-AUC",
            hue="Family",
            style="Family",
            s=140,
            palette={"supervised": "#2563EB", "unsupervised": "#DC2626"},
            ax=axes[1],
        )
        for _, r in df.iterrows():
            axes[1].text(r["Train Time (s)"], r["PR-AUC"], f" {r['Model']}", fontsize=8, va="center")
        axes[1].set_title("Training Time (s) vs Held-Out Test PR-AUC")
        axes[1].set_ylim(max(0.0, float(df["PR-AUC"].min()) - 0.1), 1.03)
        fig.tight_layout()
        p_curves = output_dir / "pr_curves_and_efficiency.png"
        fig.savefig(p_curves, dpi=140)
        plt.close(fig)
        chart_paths.append(str(p_curves))
    except ImportError as exc:
        logger.warning("Skipping training PNG charts (optional plotting library missing): %s", exc)

    # 3. Markdown Report
    badge = "SYNTHETIC DEMO DATASET" if ds_meta.get("is_synthetic") else "PUBLIC / PRODUCTION DATASET"
    lines = [
        "# SentinelAI Model Training & Comparison Report",
        "",
        f"- **Generated At:** `{comparison_payload.get('generated_at')}`",
        f"- **Dataset:** `{ds_meta.get('dataset_name')}` (`{badge}`)",
        f"- **Split Sizes (Chronological):** `{ds_meta.get('split_sizes')}`",
        f"- **Selection Criterion:** `{comparison_payload.get('selection_criterion')}` (never plain accuracy)",
        f"- **Selected Champion:** **{champion}** (`{comparison_payload.get('model_version')}`, Calibrated via `{comparison_payload.get('calibration_method')}`)",
        "",
        "## 1. Held-Out Test Set Model Comparison",
        "",
        "| Model | Family | Strategy | PR-AUC | ROC-AUC | F1 | Precision | Recall | FPR | Train Time (s) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in sorted(models, key=lambda x: x["test_metrics"]["pr_auc"], reverse=True):
        tm = m["test_metrics"]
        lines.append(
            f"| {m['model_name']} | {m['model_family']} | {m['imbalance_strategy']} | "
            f"{tm['pr_auc']:.5f} | {tm['roc_auc']:.5f} | {tm['f1_score']:.5f} | "
            f"{tm['precision']:.5f} | {tm['recall']:.5f} | {tm['false_positive_rate']:.5f} | "
            f"{m.get('training_time_seconds', 0.0):.2f} |"
        )

    lines.extend(["", "## 2. Confusion Matrices & Temporal Out-of-Time Validation", ""])
    for m in models:
        cm = m["test_metrics"]["confusion_matrix"]
        tv = m.get("temporal_validation", {})
        lines.append(
            f"- **{m['model_name']}**: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']} | "
            f"Temporal Mean PR-AUC=`{tv.get('mean_pr_auc')}`, Temporal Mean F1=`{tv.get('mean_f1')}`"
        )

    cal_m = comparison_payload.get("champion_calibrated_test_metrics", {})
    if cal_m:
        lines.extend(
            [
                "",
                "## 3. Champion Calibrated Performance",
                "",
                f"- **Brier Score:** `{cal_m.get('brier_score')}` | **ECE:** `{cal_m.get('ece')}`",
                f"- **Calibrated PR-AUC:** `{cal_m.get('pr_auc')}` | **Calibrated F1:** `{cal_m.get('f1_score')}` | **Decision Threshold:** `{cal_m.get('threshold')}`",
                "",
            ]
        )

    lines.extend(["## 4. Visual Comparison Charts", ""])
    for cp in chart_paths:
        name = Path(cp).name
        lines.append(f"![{name}]({name})")

    md_path = output_dir / "model_comparison_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "markdown_path": str(md_path),
        "chart_paths": chart_paths,
    }
