"""Fraud detection evaluation metrics emphasizing PR-AUC, Precision, Recall, F1, FPR, and Calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_arr)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob_arr >= lo) & (y_prob_arr <= hi)
        else:
            mask = (y_prob_arr >= lo) & (y_prob_arr < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            bin_acc = float(y_true_arr[mask].mean())
            bin_conf = float(y_prob_arr[mask].mean())
            ece += (cnt / n) * abs(bin_acc - bin_conf)
    return float(ece)


def find_optimal_f1_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.05
) -> float:
    """
    Find probability threshold on validation data maximizing F1 while respecting an FPR cap
    when feasible. Never pass held-out test labels here.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
    if len(thresholds) == 0:
        return 0.5

    best_thr = 0.5
    best_f1 = -1.0
    neg_total = max(int((y_true_arr == 0).sum()), 1)

    for p, r, thr in zip(precisions[:-1], recalls[:-1], thresholds):
        if p + r <= 0:
            continue
        preds = (y_prob_arr >= thr).astype(int)
        fp = int(((preds == 1) & (y_true_arr == 0)).sum())
        fpr = fp / neg_total
        f1 = 2.0 * p * r / (p + r)
        if fpr <= max_fpr and f1 > best_f1:
            best_f1 = float(f1)
            best_thr = float(thr)

    if best_f1 < 0:
        f1_scores = np.where(
            (precisions[:-1] + recalls[:-1]) > 0,
            2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12),
            0.0,
        )
        best_idx = int(np.argmax(f1_scores))
        best_thr = float(thresholds[best_idx])

    return float(np.clip(best_thr, 0.05, 0.95))


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    indices = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in indices], [round(float(y[i]), 5) for i in indices]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    is_calibrated: bool = False,
) -> dict[str, Any]:
    """Compute complete fraud detection evaluation metrics without fabricating any values."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr_val = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0

    roc_fpr, roc_tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    pr_prec, pr_rec, _ = precision_recall_curve(y_true_arr, y_prob_arr)
    roc_x, roc_y = _downsample_curve(roc_fpr, roc_tpr)
    pr_x, pr_y = _downsample_curve(pr_rec, pr_prec)

    return {
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 5),
        "f1_score": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 5),
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "false_positive_rate": round(fpr_val, 5),
        "accuracy_secondary": round(float(accuracy_score(y_true_arr, y_pred)), 5),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 5),
        "ece": round(compute_expected_calibration_error(y_true_arr, y_prob_arr), 5),
        "threshold": round(float(threshold), 5),
        "is_calibrated": is_calibrated,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "curves": {
            "roc": {"fpr": roc_x, "tpr": roc_y},
            "pr": {"recall": pr_x, "precision": pr_y},
        },
    }
