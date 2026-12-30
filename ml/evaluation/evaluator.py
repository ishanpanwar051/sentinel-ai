"""
Phase 5 Rigorous Model Evaluation, Calibration, Threshold Optimization, Error Analysis,
and Validation-Driven Model Selection System.

Guarantees:
- Model selection, threshold optimization, and calibration method choice use ONLY validation data.
- Held-out test data remains strictly untouched until final evaluation of the selected models.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from ml.config import ROOT_DIR, MLConfig
from ml.data.adapters import OperationalDemoDatasetAdapter
from ml.data.loader import DatasetLoader
from ml.evaluation.metrics import (
    compute_classification_metrics,
    compute_expected_calibration_error,
    find_optimal_f1_threshold,
)
from ml.features.behavioural import extract_causal_behavioural_features
from ml.features.engineering import add_transaction_time_and_amount_features
from ml.preprocessing.cleaner import clean_operational_dataframe, clean_public_dataframe
from ml.training.train_pipeline import _chronological_split, _score_unsupervised_model


def compute_operational_selection_score(
    metrics: dict[str, Any],
    max_fpr_target: float = 0.03,
    min_recall_target: float = 0.80,
) -> dict[str, Any]:
    """
    Compute operational selection score from validation metrics ONLY (never raw accuracy).
    Balances PR-AUC (0.40), Recall (0.25), Precision (0.20), and Low FPR (0.15),
    applying explicit gate checks against operational fraud constraints.
    """
    pr_auc = float(metrics["pr_auc"])
    recall = float(metrics["recall"])
    precision = float(metrics["precision"])
    fpr = float(metrics["false_positive_rate"])

    composite = (
        0.40 * pr_auc
        + 0.25 * recall
        + 0.20 * precision
        + 0.15 * max(0.0, 1.0 - min(fpr / max(max_fpr_target, 1e-4), 1.0))
    )
    passes_fpr_gate = fpr <= max_fpr_target
    passes_recall_gate = recall >= min_recall_target
    return {
        "operational_score": round(composite, 5),
        "passes_fpr_gate": passes_fpr_gate,
        "passes_recall_gate": passes_recall_gate,
        "meets_all_operational_gates": bool(passes_fpr_gate and passes_recall_gate),
    }


def evaluate_threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate Precision, Recall, F1, FPR, and alert volume across decision thresholds."""
    grid = thresholds or [round(0.05 * i, 2) for i in range(1, 20)]
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    total = max(len(y_arr), 1)
    rows: list[dict[str, Any]] = []

    for thr in grid:
        m = compute_classification_metrics(y_arr, p_arr, threshold=thr)
        cm = m["confusion_matrix"]
        flagged = cm["tp"] + cm["fp"]
        rows.append(
            {
                "threshold": thr,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "false_positive_rate": m["false_positive_rate"],
                "alert_volume_pct": round(flagged / total * 100.0, 3),
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tn": cm["tn"],
            }
        )
    return rows


def analyze_fp_and_fn_errors(
    df_split: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    amount_col: str = "amount",
) -> dict[str, Any]:
    """Perform detailed False Positive and False Negative diagnostics on real prediction errors."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (p_arr >= threshold).astype(int)

    fp_mask = (y_arr == 0) & (y_pred == 1)
    fn_mask = (y_arr == 1) & (y_pred == 0)
    tp_mask = (y_arr == 1) & (y_pred == 1)
    tn_mask = (y_arr == 0) & (y_pred == 0)

    def _summarize_slice(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"count": 0}
        sub = df_split.loc[mask]
        probs = p_arr[mask]
        summary: dict[str, Any] = {
            "count": cnt,
            "mean_predicted_prob": round(float(np.mean(probs)), 4),
            "min_predicted_prob": round(float(np.min(probs)), 4),
            "max_predicted_prob": round(float(np.max(probs)), 4),
        }
        if amount_col in sub.columns:
            amt = pd.to_numeric(sub[amount_col], errors="coerce").dropna()
            if not amt.empty:
                summary["mean_amount"] = round(float(amt.mean()), 2)
                summary["median_amount"] = round(float(amt.median()), 2)
                summary["max_amount"] = round(float(amt.max()), 2)
        if "payment_method" in sub.columns:
            summary["by_payment_method"] = {
                str(k): int(v) for k, v in sub["payment_method"].value_counts().head(5).items()
            }
        if "fraud_pattern" in sub.columns:
            summary["by_fraud_pattern"] = {
                str(k): int(v) for k, v in sub["fraud_pattern"].value_counts().items()
            }
        for flag in ("is_new_device", "is_new_location", "is_international_ip_mismatch", "has_customer_history"):
            if flag in sub.columns:
                summary[f"{flag}_rate"] = round(float(pd.to_numeric(sub[flag], errors="coerce").mean()), 4)
        return summary

    return {
        "threshold": round(float(threshold), 5),
        "false_positives": _summarize_slice(fp_mask),
        "false_negatives": _summarize_slice(fn_mask),
        "true_positives_count": int(tp_mask.sum()),
        "true_negatives_count": int(tn_mask.sum()),
    }


def evaluate_calibration_candidates(
    base_estimator: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Compare Uncalibrated vs Platt Sigmoid vs Isotonic calibration using 3-fold out-of-fold
    validation Brier/ECE (preventing overfitting on val), then evaluate the chosen calibrator
    on the untouched test split.
    """
    raw_val_probs = np.asarray(base_estimator.predict_proba(X_val)[:, 1], dtype=np.float64)
    raw_test_probs = np.asarray(base_estimator.predict_proba(X_test)[:, 1], dtype=np.float64)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    oof_methods: dict[str, np.ndarray] = {
        "uncalibrated": raw_val_probs,
        "sigmoid": np.zeros_like(raw_val_probs),
        "isotonic": np.zeros_like(raw_val_probs),
    }

    for method in ("sigmoid", "isotonic"):
        for tr_idx, hold_idx in skf.split(X_val, y_val):
            cal = CalibratedClassifierCV(estimator=FrozenEstimator(base_estimator), method=method)
            cal.fit(X_val[tr_idx], y_val[tr_idx])
            oof_methods[method][hold_idx] = np.asarray(
                cal.predict_proba(X_val[hold_idx])[:, 1], dtype=np.float64
            )

    val_comparison: dict[str, dict[str, float]] = {}
    for name, probs in oof_methods.items():
        val_comparison[name] = {
            "val_brier_score": round(float(brier_score_loss(y_val, probs)), 5),
            "val_ece": round(compute_expected_calibration_error(y_val, probs), 5),
        }

    # Select calibration method strictly on validation Brier Score + ECE
    best_cal_method = min(
        ("sigmoid", "isotonic"),
        key=lambda m: (val_comparison[m]["val_brier_score"], val_comparison[m]["val_ece"]),
    )

    # Fit winning calibrator on full validation set and evaluate on untouched test set
    final_calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_estimator), method=best_cal_method
    )
    final_calibrator.fit(X_val, y_val)
    cal_val_probs = np.asarray(final_calibrator.predict_proba(X_val)[:, 1], dtype=np.float64)
    cal_test_probs = np.asarray(final_calibrator.predict_proba(X_test)[:, 1], dtype=np.float64)

    uncal_test_brier = round(float(brier_score_loss(y_test, raw_test_probs)), 5)
    uncal_test_ece = round(compute_expected_calibration_error(y_test, raw_test_probs), 5)
    cal_test_brier = round(float(brier_score_loss(y_test, cal_test_probs)), 5)
    cal_test_ece = round(compute_expected_calibration_error(y_test, cal_test_probs), 5)

    frac_pos_raw, mean_pred_raw = calibration_curve(y_test, raw_test_probs, n_bins=10, strategy="uniform")
    frac_pos_cal, mean_pred_cal = calibration_curve(y_test, cal_test_probs, n_bins=10, strategy="uniform")

    return {
        "selected_calibration_method": best_cal_method,
        "validation_oof_comparison": val_comparison,
        "test_uncalibrated": {"brier_score": uncal_test_brier, "ece": uncal_test_ece},
        "test_calibrated": {"brier_score": cal_test_brier, "ece": cal_test_ece},
        "brier_improvement": round(uncal_test_brier - cal_test_brier, 5),
        "ece_improvement": round(uncal_test_ece - cal_test_ece, 5),
        "reliability_curves": {
            "uncalibrated": {
                "mean_predicted": [round(float(v), 4) for v in mean_pred_raw],
                "fraction_positive": [round(float(v), 4) for v in frac_pos_raw],
            },
            "calibrated": {
                "mean_predicted": [round(float(v), 4) for v in mean_pred_cal],
                "fraction_positive": [round(float(v), 4) for v in frac_pos_cal],
            },
        },
        "final_calibrator": final_calibrator,
        "cal_val_probs": cal_val_probs,
        "cal_test_probs": cal_test_probs,
    }


def _generate_evaluation_charts(
    eval_models: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    optimal_threshold: float,
    cal_report: dict[str, Any],
    error_report: dict[str, Any],
    output_dir: Path,
) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    # 1. Precision, Recall & PR-AUC Bar Comparison (Test)
    df_m = pd.DataFrame(
        [
            {
                "Model": m["model_name"],
                "PR-AUC": m["test_metrics"]["pr_auc"],
                "Precision": m["test_metrics"]["precision"],
                "Recall": m["test_metrics"]["recall"],
                "FPR": m["test_metrics"]["false_positive_rate"],
            }
            for m in eval_models
        ]
    ).sort_values("PR-AUC", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    melted = df_m.melt(
        id_vars=["Model"],
        value_vars=["PR-AUC", "Precision", "Recall"],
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
    ax.set_title("Model Evaluation — PR-AUC, Precision & Recall (Untouched Test Set)")
    ax.tick_params(axis="x", rotation=16)
    fig.tight_layout()
    p1 = output_dir / "01_precision_recall_comparison.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Confusion Matrices Grid across all 6 Models
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for idx, m in enumerate(eval_models[:6]):
        ax = axes.flat[idx]
        cm = m["test_metrics"]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Act 0", "Act 1"],
            ax=ax,
        )
        ax.set_title(f"{m['model_name']}\nPR-AUC={m['test_metrics']['pr_auc']:.3f} | FPR={m['test_metrics']['false_positive_rate']:.4f}")
    fig.suptitle("Held-Out Test Confusion Matrices — All 6 Models", y=1.01)
    fig.tight_layout()
    p2 = output_dir / "02_confusion_matrices_grid.png"
    fig.savefig(p2, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3. Threshold Optimization Curve
    t_df = pd.DataFrame(threshold_rows)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(t_df["threshold"], t_df["precision"], label="Precision", linewidth=2.2, color="#10B981")
    ax.plot(t_df["threshold"], t_df["recall"], label="Recall", linewidth=2.2, color="#2563EB")
    ax.plot(t_df["threshold"], t_df["f1_score"], label="F1 Score", linewidth=2.2, color="#F59E0B")
    ax.plot(t_df["threshold"], t_df["false_positive_rate"], label="FPR", linestyle="--", color="#DC2626")
    ax.axvline(optimal_threshold, linestyle=":", color="#0F172A", linewidth=2, label=f"Optimal Val Thr ({optimal_threshold:.3f})")
    ax.set_title("Threshold Sweep & Operational Optimization (Champion Model)")
    ax.set_xlabel("Decision Probability Threshold")
    ax.set_ylabel("Metric Value")
    ax.legend()
    fig.tight_layout()
    p3 = output_dir / "03_threshold_optimization.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Calibration Reliability Curve (Uncalibrated vs Calibrated on Test Set)
    rel = cal_report["reliability_curves"]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", label="Perfect Calibration")
    ax.plot(
        rel["uncalibrated"]["mean_predicted"],
        rel["uncalibrated"]["fraction_positive"],
        marker="s",
        linewidth=2,
        color="#F59E0B",
        label=f"Uncalibrated (ECE={cal_report['test_uncalibrated']['ece']:.4f})",
    )
    ax.plot(
        rel["calibrated"]["mean_predicted"],
        rel["calibrated"]["fraction_positive"],
        marker="o",
        linewidth=2.3,
        color="#2563EB",
        label=f"Calibrated [{cal_report['selected_calibration_method']}] (ECE={cal_report['test_calibrated']['ece']:.4f})",
    )
    ax.set_title("Calibration Reliability Diagram (Untouched Test Set)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Fraud Positives")
    ax.legend()
    fig.tight_layout()
    p4 = output_dir / "04_calibration_reliability.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Generalization Gap (Validation vs Held-Out Test PR-AUC)
    gen_rows = []
    for m in eval_models:
        gen_rows.append({"Model": m["model_name"], "Split": "Validation", "PR-AUC": m["validation_metrics"]["pr_auc"]})
        gen_rows.append({"Model": m["model_name"], "Split": "Untouched Test", "PR-AUC": m["test_metrics"]["pr_auc"]})
    g_df = pd.DataFrame(gen_rows)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    sns.barplot(data=g_df, x="Model", y="PR-AUC", hue="Split", palette=["#6366F1", "#10B981"], ax=ax)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Generalization Check: Validation vs Untouched Test PR-AUC")
    ax.tick_params(axis="x", rotation=16)
    fig.tight_layout()
    p5 = output_dir / "05_generalization_gap.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    saved.append(str(p5))

    # 6. FP vs FN Error Diagnostics Summary Bar
    fp_info = error_report["false_positives"]
    fn_info = error_report["false_negatives"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].bar(
        ["False Positives", "False Negatives"],
        [fp_info.get("count", 0), fn_info.get("count", 0)],
        color=["#F59E0B", "#DC2626"],
    )
    axes[0].set_title("Champion Error Counts on Untouched Test")
    axes[0].set_ylabel("Count")

    axes[1].bar(
        ["FP Mean Amt", "FN Mean Amt"],
        [fp_info.get("mean_amount", 0.0), fn_info.get("mean_amount", 0.0)],
        color=["#F59E0B", "#DC2626"],
    )
    axes[1].set_title("Average Transaction Amount ($) in Errors")
    axes[1].set_ylabel("Amount ($)")
    fig.tight_layout()
    p6 = output_dir / "06_error_analysis_fp_fn.png"
    fig.savefig(p6, dpi=140)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def run_phase5_evaluation(
    dataset_type: str = "operational",
    n_synthetic: int = 20000,
    max_fpr_target: float = 0.03,
    min_recall_target: float = 0.85,
    output_dir: Path | None = None,
    config: MLConfig | None = None,
) -> dict[str, Any]:
    """
    Execute Phase 5 validation-driven evaluation, threshold optimization, calibration selection,
    FP/FN error analysis, generalization check, and final selection on untouched test data.
    """
    cfg = config or MLConfig()
    trained_dir = cfg.models_dir / "trained" / dataset_type
    prep_path = trained_dir / "preprocessing_pipeline.joblib"
    if not prep_path.exists():
        raise FileNotFoundError(
            f"Saved preprocessing artifact not found at '{prep_path}'. Run Phase 4 training first."
        )

    prep_bundle = joblib.load(prep_path)
    imputer = prep_bundle["imputer"]
    transformer = prep_bundle["feature_transformer"]
    feature_cols = prep_bundle["numeric_cols"] + prep_bundle["categorical_cols"]

    # Reconstruct exact deterministic chronological splits used by Phase 4
    loader = DatasetLoader(cfg)
    if dataset_type == "operational":
        raw_df, metadata, _ = OperationalDemoDatasetAdapter().load_or_generate(
            cfg, n_transactions=n_synthetic
        )
        cleaned_df, _ = clean_operational_dataframe(raw_df)
        feat_df = extract_causal_behavioural_features(cleaned_df)
        target_col = "is_fraud"
        amount_col = "amount"
    elif dataset_type == "creditcard":
        raw_df, metadata, _ = loader.load("creditcard", allow_synthetic_fallback=True, n_synthetic=n_synthetic)
        cleaned_df, _ = clean_public_dataframe(raw_df, "Class", "Time")
        feat_df = add_transaction_time_and_amount_features(cleaned_df, "creditcard")
        target_col = "Class"
        amount_col = "Amount"
    else:
        raw_df, metadata, _ = loader.load("ieee_cis", allow_synthetic_fallback=True, n_synthetic=n_synthetic)
        cleaned_df, _ = clean_public_dataframe(raw_df, "isFraud", "TransactionDT")
        feat_df = add_transaction_time_and_amount_features(cleaned_df, "ieee_cis")
        target_col = "isFraud"
        amount_col = "TransactionAmt"

    _, val_df, test_df = _chronological_split(
        feat_df, target_col=target_col, val_size=cfg.val_size, test_size=cfg.test_size
    )
    y_val = val_df[target_col].to_numpy(dtype=int)
    y_test = test_df[target_col].to_numpy(dtype=int)

    X_val = transformer.transform(imputer.transform(val_df[feature_cols]))
    X_test = transformer.transform(imputer.transform(test_df[feature_cols]))

    model_specs = [
        ("Logistic Regression", "logistic_regression.joblib", "supervised"),
        ("Random Forest", "random_forest.joblib", "supervised"),
        ("XGBoost", "xgboost.joblib", "supervised"),
        ("LightGBM", "lightgbm.joblib", "supervised"),
        ("HistGradientBoosting", "histgradientboosting.joblib", "supervised"),
        ("Isolation Forest", "isolation_forest.joblib", "unsupervised"),
        ("Local Outlier Factor", "local_outlier_factor.joblib", "unsupervised"),
    ]

    evaluated_models: list[dict[str, Any]] = []
    loaded_estimators: dict[str, Any] = {}
    val_probs_map: dict[str, np.ndarray] = {}
    test_probs_map: dict[str, np.ndarray] = {}

    for model_name, filename, family in model_specs:
        m_path = trained_dir / filename
        if not m_path.exists():
            continue
        est = joblib.load(m_path)
        loaded_estimators[model_name] = est

        if family == "supervised":
            v_probs = np.asarray(est.predict_proba(X_val)[:, 1], dtype=np.float64)
            t_probs = np.asarray(est.predict_proba(X_test)[:, 1], dtype=np.float64)
            max_fpr_cap = max_fpr_target
        else:
            v_probs, t_probs, _ = _score_unsupervised_model(est, X_val, X_test)
            max_fpr_cap = max(max_fpr_target, 0.06)

        val_probs_map[model_name] = v_probs
        test_probs_map[model_name] = t_probs

        # Optimize operational threshold strictly on VALIDATION set
        opt_thr = find_optimal_f1_threshold(y_val, v_probs, max_fpr=max_fpr_cap)
        val_m = compute_classification_metrics(y_val, v_probs, threshold=opt_thr, is_calibrated=False)
        test_m = compute_classification_metrics(y_test, t_probs, threshold=opt_thr, is_calibrated=False)
        sel_score = compute_operational_selection_score(
            val_m, max_fpr_target=max_fpr_target, min_recall_target=min_recall_target
        )

        pr_gap = round(float(val_m["pr_auc"] - test_m["pr_auc"]), 5)
        f1_gap = round(float(val_m["f1_score"] - test_m["f1_score"]), 5)

        evaluated_models.append(
            {
                "model_name": model_name,
                "model_family": family,
                "optimal_val_threshold": round(opt_thr, 5),
                "validation_selection_score": sel_score,
                "validation_metrics": val_m,
                "test_metrics": test_m,
                "generalization": {
                    "pr_auc_gap_val_minus_test": pr_gap,
                    "f1_gap_val_minus_test": f1_gap,
                    "status": "OVERFITTING_RISK" if pr_gap > 0.08 else "GOOD_GENERALIZATION",
                },
            }
        )

    # Select winning supervised model STRICTLY using validation operational score & PR-AUC
    supervised_evals = [m for m in evaluated_models if m["model_family"] == "supervised"]
    winner_entry = max(
        supervised_evals,
        key=lambda m: (
            m["validation_selection_score"]["meets_all_operational_gates"],
            m["validation_metrics"]["pr_auc"],
            m["validation_selection_score"]["operational_score"],
        ),
    )
    winner_name = winner_entry["model_name"]
    winner_est = loaded_estimators[winner_name]
    base_est = winner_est.named_steps["clf"] if hasattr(winner_est, "named_steps") else winner_est

    # Calibration selection (3-fold OOF on validation) + final untouched test calibration check
    cal_analysis = evaluate_calibration_candidates(
        base_estimator=base_est,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        random_state=cfg.random_state,
    )
    cal_val_probs = cal_analysis.pop("cal_val_probs")
    cal_test_probs = cal_analysis.pop("cal_test_probs")
    cal_analysis.pop("final_calibrator")

    # Threshold optimization & sweep using calibrated validation probabilities
    cal_opt_thr = find_optimal_f1_threshold(y_val, cal_val_probs, max_fpr=max_fpr_target)
    cal_val_metrics = compute_classification_metrics(
        y_val, cal_val_probs, threshold=cal_opt_thr, is_calibrated=True
    )
    cal_test_metrics = compute_classification_metrics(
        y_test, cal_test_probs, threshold=cal_opt_thr, is_calibrated=True
    )

    val_threshold_sweep = evaluate_threshold_sweep(y_val, cal_val_probs)
    test_threshold_sweep = evaluate_threshold_sweep(y_test, cal_test_probs)

    # False Positive & False Negative Error Analysis on untouched test split
    error_analysis_test = analyze_fp_and_fn_errors(
        df_split=test_df,
        y_true=y_test,
        y_prob=cal_test_probs,
        threshold=cal_opt_thr,
        amount_col=amount_col,
    )

    out_dir = output_dir or (ROOT_DIR / "reports" / "evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = _generate_evaluation_charts(
        eval_models=evaluated_models,
        threshold_rows=test_threshold_sweep,
        optimal_threshold=cal_opt_thr,
        cal_report=cal_analysis,
        error_report=error_analysis_test,
        output_dir=out_dir,
    )

    threshold_payload = {
        "champion_model": winner_name,
        "selected_on": "validation_split",
        "optimal_threshold": round(cal_opt_thr, 5),
        "default_threshold_0_50_test": compute_classification_metrics(
            y_test, cal_test_probs, threshold=0.50, is_calibrated=True
        ),
        "optimal_threshold_test": cal_test_metrics,
        "validation_threshold_sweep": val_threshold_sweep,
        "test_threshold_sweep": test_threshold_sweep,
    }
    (out_dir / "threshold_analysis.json").write_text(
        json.dumps(threshold_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "calibration_analysis.json").write_text(
        json.dumps(cal_analysis, indent=2), encoding="utf-8"
    )

    final_perf_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": metadata.dataset_name,
        "is_synthetic": metadata.is_synthetic,
        "selection_policy": {
            "split_used_for_selection": "validation",
            "untouched_final_eval_split": "test",
            "max_fpr_target": max_fpr_target,
            "min_recall_target": min_recall_target,
            "selection_weights": {
                "pr_auc": 0.40,
                "recall": 0.25,
                "precision": 0.20,
                "low_fpr": 0.15,
            },
        },
        "selected_champion": winner_name,
        "champion_calibration_method": cal_analysis["selected_calibration_method"],
        "champion_optimal_threshold": round(cal_opt_thr, 5),
        "champion_calibrated_validation_metrics": cal_val_metrics,
        "champion_calibrated_test_metrics": cal_test_metrics,
        "error_analysis_test": error_analysis_test,
        "models": evaluated_models,
        "chart_paths": chart_paths,
    }
    (out_dir / "model_performance_final.json").write_text(
        json.dumps(final_perf_payload, indent=2), encoding="utf-8"
    )

    # Render Final Model Selection Markdown Report
    md_lines = [
        "# SentinelAI Phase 5 — Final Model Evaluation & Selection Report",
        "",
        f"- **Generated At:** `{final_perf_payload['generated_at']}`",
        f"- **Dataset:** `{metadata.dataset_name}` (`{'SYNTHETIC DEMO' if metadata.is_synthetic else 'PUBLIC CSV'}`)",
        f"- **Validation-Selected Champion:** **{winner_name}**",
        f"- **Selected Calibration Method:** `{cal_analysis['selected_calibration_method']}` (evaluated via 3-fold OOF validation Brier/ECE)",
        f"- **Optimal Operational Threshold:** `{cal_opt_thr:.5f}` (selected on validation under `FPR <= {max_fpr_target}`)",
        "",
        "## 1. Model Selection Comparison (Validation Selection -> Untouched Test Verification)",
        "",
        "| Model | Family | Val PR-AUC | Val Op-Score | Test PR-AUC | Test Precision | Test Recall | Test F1 | Test FPR | Generalization |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for m in sorted(evaluated_models, key=lambda x: x["test_metrics"]["pr_auc"], reverse=True):
        vm = m["validation_metrics"]
        tm = m["test_metrics"]
        md_lines.append(
            f"| {m['model_name']} | {m['model_family']} | {vm['pr_auc']:.5f} | "
            f"{m['validation_selection_score']['operational_score']:.5f} | "
            f"{tm['pr_auc']:.5f} | {tm['precision']:.5f} | {tm['recall']:.5f} | "
            f"{tm['f1_score']:.5f} | {tm['false_positive_rate']:.5f} | {m['generalization']['status']} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Calibration Analysis (Untouched Test Set)",
            "",
            f"- **Uncalibrated Test:** Brier=`{cal_analysis['test_uncalibrated']['brier_score']}`, ECE=`{cal_analysis['test_uncalibrated']['ece']}`",
            f"- **Calibrated ({cal_analysis['selected_calibration_method']}) Test:** Brier=`{cal_analysis['test_calibrated']['brier_score']}`, ECE=`{cal_analysis['test_calibrated']['ece']}`",
            f"- **Calibrated Champion Test Performance:** PR-AUC=`{cal_test_metrics['pr_auc']}`, Precision=`{cal_test_metrics['precision']}`, Recall=`{cal_test_metrics['recall']}`, F1=`{cal_test_metrics['f1_score']}`, FPR=`{cal_test_metrics['false_positive_rate']}`",
            "",
            "## 3. False Positive & False Negative Diagnostics (Untouched Test Set)",
            "",
            f"- **False Positives:** `{error_analysis_test['false_positives']}`",
            f"- **False Negatives:** `{error_analysis_test['false_negatives']}`",
            "",
            "## 4. Threshold Comparison (Default 0.50 vs Optimized)",
            "",
            f"- **Default 0.50:** Precision=`{threshold_payload['default_threshold_0_50_test']['precision']}`, Recall=`{threshold_payload['default_threshold_0_50_test']['recall']}`, F1=`{threshold_payload['default_threshold_0_50_test']['f1_score']}`, FPR=`{threshold_payload['default_threshold_0_50_test']['false_positive_rate']}`",
            f"- **Optimized ({cal_opt_thr:.3f}):** Precision=`{cal_test_metrics['precision']}`, Recall=`{cal_test_metrics['recall']}`, F1=`{cal_test_metrics['f1_score']}`, FPR=`{cal_test_metrics['false_positive_rate']}`",
            "",
            "## 5. Visualizations",
            "",
        ]
    )
    for cp in chart_paths:
        name = Path(cp).name
        md_lines.append(f"![{name}]({name})")

    md_path = out_dir / "final_model_selection_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "report_md": str(md_path),
        "performance_json": str(out_dir / "model_performance_final.json"),
        "threshold_json": str(out_dir / "threshold_analysis.json"),
        "calibration_json": str(out_dir / "calibration_analysis.json"),
        "charts": chart_paths,
        "summary": final_perf_payload,
    }
