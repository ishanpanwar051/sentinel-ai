"""
Class imbalance handling & leakage-free SMOTE-in-CV pipeline builders.

Guarantees:
1. SMOTE is NEVER applied prior to train/validation/test splitting.
2. Inside K-Fold cross-validation, SMOTE oversamples ONLY the current training fold;
   validation folds retain the authentic imbalanced distribution.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold


def compute_class_imbalance_stats(y: np.ndarray) -> dict[str, Any]:
    """Compute exact class counts, prevalence, and recommended scale_pos_weight."""
    y_arr = np.asarray(y, dtype=int)
    pos = int((y_arr == 1).sum())
    neg = int((y_arr == 0).sum())
    total = pos + neg
    rate = float(pos / max(total, 1))
    scale_pos = float(neg / max(pos, 1))
    return {
        "total": total,
        "positive_fraud": pos,
        "negative_genuine": neg,
        "fraud_rate": round(rate, 6),
        "imbalance_ratio": round(scale_pos, 3),
        "recommended_scale_pos_weight": round(scale_pos, 3),
    }


def build_smote_training_pipeline(
    estimator: BaseEstimator,
    preprocessors: list[tuple[str, Any]] | None = None,
    sampling_strategy: float = 0.25,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> ImbPipeline:
    """
    Construct an imblearn Pipeline where preprocessing steps and SMOTE execute strictly
    on training folds during `.fit()` / `cross_validate()`, leaving validation/test untouched.
    """
    steps: list[tuple[str, Any]] = list(preprocessors or [])
    steps.append(
        (
            "smote",
            SMOTE(
                sampling_strategy=sampling_strategy,
                k_neighbors=k_neighbors,
                random_state=random_state,
            ),
        )
    )
    steps.append(("classifier", estimator))
    return ImbPipeline(steps=steps)


def evaluate_smote_strictly_inside_cv(
    estimator: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    preprocessors: list[tuple[str, Any]] | None = None,
    n_splits: int = 5,
    sampling_strategy: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Run Stratified K-Fold CV verifying SMOTE fits only inside training folds and
    validation folds keep authentic untouched positive/negative counts.
    """
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        X_va, y_va = X_train[va_idx], y_train[va_idx]

        # Adjust k_neighbors safely if fold minority count is small
        min_pos = int((y_tr == 1).sum())
        k_nb = max(1, min(5, min_pos - 1))
        pos_ratio_tr = min_pos / max(int((y_tr == 0).sum()), 1)
        eff_strategy = max(sampling_strategy, min(0.5, pos_ratio_tr * 2.0))

        pipe = build_smote_training_pipeline(
            estimator=estimator,
            preprocessors=preprocessors,
            sampling_strategy=eff_strategy,
            k_neighbors=k_nb,
            random_state=random_state + fold_idx,
        )
        pipe.fit(X_tr, y_tr)
        probs = np.asarray(pipe.predict_proba(X_va)[:, 1], dtype=np.float64)
        preds = (probs >= 0.5).astype(int)

        fold_metrics.append(
            {
                "fold": fold_idx + 1,
                "train_fold_rows": int(len(y_tr)),
                "val_fold_rows": int(len(y_va)),
                "val_fold_positives": int((y_va == 1).sum()),
                "pr_auc": round(float(average_precision_score(y_va, probs)), 5),
                "roc_auc": round(float(roc_auc_score(y_va, probs)), 5),
                "precision": round(float(precision_score(y_va, preds, zero_division=0)), 5),
                "recall": round(float(recall_score(y_va, preds, zero_division=0)), 5),
                "f1": round(float(f1_score(y_va, preds, zero_division=0)), 5),
            }
        )

    return {
        "n_splits": n_splits,
        "folds": fold_metrics,
        "mean_pr_auc": round(float(np.mean([f["pr_auc"] for f in fold_metrics])), 5),
        "mean_roc_auc": round(float(np.mean([f["roc_auc"] for f in fold_metrics])), 5),
        "mean_f1": round(float(np.mean([f["f1"] for f in fold_metrics])), 5),
    }
