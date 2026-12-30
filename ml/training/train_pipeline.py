"""
SentinelAI ML Training Pipeline.

Implements:
- Dataset validation & cleaning (Operational Demo, Kaggle CreditCard, IEEE-CIS)
- Leakage-free chronological train / validation / test split
- Causal behavioural feature engineering & train-fit scaling/encoding
- Stratified K-Fold CV comparing SMOTE vs class-weighting
- Hyperparameter optimization optimizing PR-AUC (never accuracy)
- Supervised models: Logistic Regression, Random Forest, XGBoost, LightGBM
- Unsupervised anomaly models: Isolation Forest, Local Outlier Factor (novelty=True)
- Probability calibration (Platt sigmoid) & Brier/ECE evaluation
- SHAP global importance & MLflow experiment/model registry tracking
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import LocalOutlierFactor
from xgboost import XGBClassifier

from ml.config import ROOT_DIR, MLConfig
from ml.data.adapters import OperationalDemoDatasetAdapter
from ml.data.loader import DatasetLoader
from ml.eda import generate_eda_summary
from ml.evaluation.drift import build_reference_stats
from ml.evaluation.metrics import (
    compute_classification_metrics,
    compute_expected_calibration_error,
    find_optimal_f1_threshold,
)
from ml.explainability.shap_explainer import build_shap_explainer, compute_global_shap_importance
from ml.features.behavioural import extract_causal_behavioural_features
from ml.features.engineering import add_transaction_time_and_amount_features
from ml.features.pipeline import TabularFeatureTransformer
from ml.mlops.integrity import compute_dataset_fingerprint, write_bundle_manifest
from ml.preprocessing.cleaner import (
    LeakageFreeImputer,
    clean_operational_dataframe,
    clean_public_dataframe,
)
from ml.training.reporting import (
    evaluate_temporal_expanding_validation,
    generate_model_comparison_report,
)

# Silence MLflow agent hint banner (do not mask sklearn deprecations)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


def _select_and_fit_calibrator(
    base_estimator: Any,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    random_state: int = 42,
) -> tuple[CalibratedClassifierCV, str, dict[str, dict[str, float]]]:
    """Compare Platt sigmoid vs isotonic via 3-fold OOF on calibration split (never touches test)."""
    raw_probs = np.asarray(base_estimator.predict_proba(X_cal)[:, 1], dtype=np.float64)
    oof: dict[str, np.ndarray] = {
        "uncalibrated": raw_probs,
        "sigmoid": np.zeros_like(raw_probs),
        "isotonic": np.zeros_like(raw_probs),
    }
    n_pos = int((y_cal == 1).sum())
    n_neg = int((y_cal == 0).sum())
    n_splits = min(3, n_pos, n_neg)
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        for method in ("sigmoid", "isotonic"):
            for tr_idx, hold_idx in skf.split(X_cal, y_cal):
                cal = CalibratedClassifierCV(estimator=FrozenEstimator(base_estimator), method=method)
                cal.fit(X_cal[tr_idx], y_cal[tr_idx])
                oof[method][hold_idx] = np.asarray(cal.predict_proba(X_cal[hold_idx])[:, 1], dtype=np.float64)
        cal_report = {
            name: {
                "brier_score": round(float(brier_score_loss(y_cal, probs)), 5),
                "ece": round(compute_expected_calibration_error(y_cal, probs), 5),
            }
            for name, probs in oof.items()
        }
        best_method = min(
            ("sigmoid", "isotonic"),
            key=lambda m: (cal_report[m]["brier_score"], cal_report[m]["ece"]),
        )
    else:
        best_method = "sigmoid"
        cal_report = {
            "uncalibrated": {
                "brier_score": round(float(brier_score_loss(y_cal, raw_probs)), 5),
                "ece": round(compute_expected_calibration_error(y_cal, raw_probs), 5),
            }
        }

    final_cal = CalibratedClassifierCV(estimator=FrozenEstimator(base_estimator), method=best_method)
    final_cal.fit(X_cal, y_cal)
    return final_cal, best_method, cal_report


def _chronological_split(
    df: pd.DataFrame, target_col: str, val_size: float = 0.20, test_size: float = 0.20
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split strictly chronologically (60% train / 20% val / 20% test) to prevent future leakage."""
    n = len(df)
    train_end = int(n * (1.0 - val_size - test_size))
    val_end = int(n * (1.0 - test_size))
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    # Ensure every split contains positives; fallback to stratified only if a temporal block has <3 positives
    if (
        int((train_df[target_col] == 1).sum()) < 5
        or int((val_df[target_col] == 1).sum()) < 3
        or int((test_df[target_col] == 1).sum()) < 3
    ):
        from sklearn.model_selection import train_test_split

        train_val, test_df = train_test_split(
            df, test_size=test_size, stratify=df[target_col], random_state=42
        )
        rel_val = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(
            train_val, test_size=rel_val, stratify=train_val[target_col], random_state=42
        )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _score_unsupervised_model(
    model: Any,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Map raw unsupervised anomaly scores (-decision_function) to [0, 1] using validation bounds."""
    val_raw = -np.asarray(model.decision_function(X_val), dtype=np.float64)
    test_raw = -np.asarray(model.decision_function(X_test), dtype=np.float64)

    lo = float(np.quantile(val_raw, 0.01))
    hi = float(np.quantile(val_raw, 0.995))
    denom = max(hi - lo, 1e-6)
    val_scores = np.clip((val_raw - lo) / denom, 0.0, 1.0)
    test_scores = np.clip((test_raw - lo) / denom, 0.0, 1.0)
    return val_scores, test_scores, {"min": lo, "max": hi}


def run_training_pipeline(
    dataset_type: str = "operational",
    dataset_path: Path | None = None,
    identity_path: Path | None = None,
    n_synthetic: int = 20000,
    allow_synthetic_fallback: bool = True,
    cv_folds: int | None = None,
    reports_dir: Path | None = None,
    save_individual_models: bool = True,
    config: MLConfig | None = None,
) -> dict[str, Any]:
    """Execute full ML training, CV, temporal validation, HPO, calibration, SHAP, and MLflow registration."""
    cfg = config or MLConfig()
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.mlruns_dir.mkdir(parents=True, exist_ok=True)
    effective_cv_folds = cv_folds or cfg.cv_folds
    loader = DatasetLoader(cfg)

    # 1. Load & Validate Dataset
    if dataset_type == "operational":
        adapter = OperationalDemoDatasetAdapter()
        raw_df, metadata, val_report = adapter.load_or_generate(
            cfg, csv_path=dataset_path, n_transactions=n_synthetic
        )
        if not val_report.is_valid:
            raise ValueError(f"Dataset validation failed: {val_report.errors}")
        cleaned_df, clean_summary = clean_operational_dataframe(raw_df)
        eda_summary = generate_eda_summary(
            cleaned_df, "is_fraud", metadata.dataset_name, metadata.is_synthetic, "amount"
        )
        feat_df = extract_causal_behavioural_features(cleaned_df)
        target_col = "is_fraud"
        num_cols = [c for c in cfg.numeric_features if c in feat_df.columns]
        cat_cols = [c for c in cfg.categorical_features if c in feat_df.columns]
    elif dataset_type == "creditcard":
        raw_df, metadata, val_report = loader.load(
            "creditcard",
            csv_path=dataset_path,
            allow_synthetic_fallback=allow_synthetic_fallback,
            n_synthetic=n_synthetic,
        )
        if not val_report.is_valid:
            raise ValueError(f"CreditCard dataset validation failed: {val_report.errors}")
        cleaned_df, clean_summary = clean_public_dataframe(raw_df, "Class", "Time")
        eda_summary = generate_eda_summary(
            cleaned_df, "Class", metadata.dataset_name, metadata.is_synthetic, "Amount"
        )
        feat_df = add_transaction_time_and_amount_features(cleaned_df, "creditcard")
        target_col = "Class"
        num_cols = [c for c in feat_df.columns if c not in ("Class",)]
        cat_cols = []
    elif dataset_type == "ieee_cis":
        raw_df, metadata, val_report = loader.load(
            "ieee_cis",
            csv_path=dataset_path,
            identity_path=identity_path,
            allow_synthetic_fallback=allow_synthetic_fallback,
            n_synthetic=n_synthetic,
        )
        if not val_report.is_valid:
            raise ValueError(f"IEEE-CIS dataset validation failed: {val_report.errors}")
        cleaned_df, clean_summary = clean_public_dataframe(raw_df, "isFraud", "TransactionDT")
        eda_summary = generate_eda_summary(
            cleaned_df, "isFraud", metadata.dataset_name, metadata.is_synthetic, "TransactionAmt"
        )
        feat_df = add_transaction_time_and_amount_features(cleaned_df, "ieee_cis")
        target_col = "isFraud"
        drop_cols = {"TransactionID", "isFraud"}
        num_cols = [
            c for c in feat_df.select_dtypes(include=[np.number]).columns if c not in drop_cols
        ][:60]
        cat_cols = [
            c for c in feat_df.select_dtypes(include=["object", "category", "string"]).columns
        ][:12]
    else:
        raise ValueError(f"Unknown dataset_type '{dataset_type}'")

    # 2. Leakage-Free Chronological Split (60% Train / 20% Val [select + cal] / 20% Test)
    ts_col_name = {"operational": "timestamp", "creditcard": "Time", "ieee_cis": "TransactionDT"}.get(dataset_type)
    dataset_fingerprint = compute_dataset_fingerprint(
        cleaned_df,
        dataset_name=metadata.dataset_name,
        target_col=target_col,
        timestamp_col=ts_col_name,
    )
    train_df, val_df, test_df = _chronological_split(
        feat_df, target_col=target_col, val_size=cfg.val_size, test_size=cfg.test_size
    )

    y_train = train_df[target_col].to_numpy(dtype=int)
    y_val = val_df[target_col].to_numpy(dtype=int)
    y_test = test_df[target_col].to_numpy(dtype=int)

    # Disjoint chronological validation sub-splits prevent reusing val_select for calibration/thresholding
    val_mid = len(val_df) // 2
    val_sel_slice = slice(0, val_mid)
    val_cal_slice = slice(val_mid, len(val_df))
    if (
        len(val_df) >= 400
        and int((y_val[val_sel_slice] == 1).sum()) >= 5
        and int((y_val[val_cal_slice] == 1).sum()) >= 5
    ):
        validation_split_strategy = "disjoint_chronological_val_select_and_val_cal"
    else:
        val_sel_slice = slice(0, len(val_df))
        val_cal_slice = slice(0, len(val_df))
        validation_split_strategy = "oof_calibration_small_val_fallback"

    # 3. Fit Imputer & Scaler/Encoder STRICTLY on Train Split
    feature_cols = num_cols + cat_cols
    imputer = LeakageFreeImputer(numeric_cols=num_cols, categorical_cols=cat_cols)
    X_train_clean = imputer.fit_transform(train_df[feature_cols])
    X_val_clean = imputer.transform(val_df[feature_cols])
    X_test_clean = imputer.transform(test_df[feature_cols])

    transformer = TabularFeatureTransformer(
        numeric_features=num_cols, categorical_features=cat_cols, categorical_strategy="ordinal"
    )
    X_train = transformer.fit_transform(X_train_clean)
    X_val = transformer.transform(X_val_clean)
    X_test = transformer.transform(X_test_clean)
    X_val_select, y_val_select = X_val[val_sel_slice], y_val[val_sel_slice]
    X_val_cal, y_val_cal = X_val[val_cal_slice], y_val[val_cal_slice]
    feature_names = list(transformer.feature_names_ or feature_cols)

    pos_train = max(int((y_train == 1).sum()), 1)
    neg_train = max(int((y_train == 0).sum()), 1)
    scale_pos = float(neg_train / pos_train)
    fraud_prevalence = float(pos_train / max(len(y_train), 1))

    # 4. Configure MLflow Tracking
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    artifacts_dir = cfg.mlruns_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if mlflow.get_experiment_by_name(cfg.mlflow_experiment_name) is None:
        mlflow.create_experiment(
            cfg.mlflow_experiment_name,
            artifact_location=artifacts_dir.resolve().as_uri(),
        )
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    cv = StratifiedKFold(n_splits=effective_cv_folds, shuffle=True, random_state=cfg.random_state)
    scoring_cv = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    # Evaluate SMOTE inside CV vs Class Weighting explicitly on Logistic Regression & LightGBM
    smote_benchmark: dict[str, Any] = {}
    smote_ratio = min(0.25, max(fraud_prevalence * 4.0, 0.12))
    smote_pipe = ImbPipeline(
        [
            ("smote", SMOTE(sampling_strategy=smote_ratio, random_state=cfg.random_state)),
            (
                "clf",
                LogisticRegression(max_iter=1000, alpha=1.0, random_state=cfg.random_state),
            ),
        ]
    )
    smote_cv = cross_validate(
        smote_pipe, X_train, y_train, cv=cv, scoring=scoring_cv, n_jobs=1
    )
    smote_benchmark["logistic_regression_with_smote"] = {
        "cv_pr_auc_mean": round(float(np.mean(smote_cv["test_pr_auc"])), 5),
        "cv_roc_auc_mean": round(float(np.mean(smote_cv["test_roc_auc"])), 5),
        "cv_f1_mean": round(float(np.mean(smote_cv["test_f1"])), 5),
        "cv_recall_mean": round(float(np.mean(smote_cv["test_recall"])), 5),
        "cv_precision_mean": round(float(np.mean(smote_cv["test_precision"])), 5),
    }
    if cat_cols:
        oh_transformer = TabularFeatureTransformer(
            numeric_features=num_cols, categorical_features=cat_cols, categorical_strategy="onehot"
        )
        X_train_oh = oh_transformer.fit_transform(X_train_clean)
        smote_oh_cv = cross_validate(
            smote_pipe, X_train_oh, y_train, cv=cv, scoring=scoring_cv, n_jobs=1
        )
        smote_benchmark["logistic_regression_onehot_with_smote"] = {
            "cv_pr_auc_mean": round(float(np.mean(smote_oh_cv["test_pr_auc"])), 5),
            "cv_roc_auc_mean": round(float(np.mean(smote_oh_cv["test_roc_auc"])), 5),
            "cv_f1_mean": round(float(np.mean(smote_oh_cv["test_f1"])), 5),
            "cv_recall_mean": round(float(np.mean(smote_oh_cv["test_recall"])), 5),
            "cv_precision_mean": round(float(np.mean(smote_oh_cv["test_precision"])), 5),
        }

    # 5. Define Supervised Model Search Spaces (Optimizing PR-AUC, NEVER Accuracy)
    supervised_specs: dict[str, tuple[Any, dict[str, list[Any]], int]] = {
        "Logistic Regression": (
            ImbPipeline(
                [
                    ("smote", SMOTE(sampling_strategy=smote_ratio, random_state=cfg.random_state)),
                    ("clf", LogisticRegression(max_iter=1200, random_state=cfg.random_state)),
                ]
            ),
            {"clf__alpha": [0.4, 1.0, 2.0, 10.0], "clf__class_weight": [None, "balanced"]},
            6,
        ),
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=cfg.random_state,
                n_jobs=4,
            ),
            {
                "n_estimators": [120, 200],
                "max_depth": [8, 12, 16],
                "min_samples_leaf": [2, 5, 10],
                "max_features": ["sqrt", 0.6],
            },
            5,
        ),
        "XGBoost": (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="aucpr",
                scale_pos_weight=scale_pos,
                tree_method="hist",
                random_state=cfg.random_state,
                n_jobs=4,
            ),
            {
                "n_estimators": [140, 220],
                "max_depth": [4, 6, 8],
                "learning_rate": [0.03, 0.06, 0.1],
                "subsample": [0.8, 0.95],
                "colsample_bytree": [0.75, 0.9],
                "min_child_weight": [2, 5],
            },
            6,
        ),
        "LightGBM": (
            LGBMClassifier(
                class_weight="balanced",
                random_state=cfg.random_state,
                n_jobs=4,
                verbose=-1,
            ),
            {
                "n_estimators": [140, 220],
                "max_depth": [5, 8, -1],
                "num_leaves": [23, 31, 47],
                "learning_rate": [0.03, 0.06, 0.1],
                "subsample": [0.8, 0.95],
                "min_child_samples": [15, 30],
            },
            6,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                class_weight="balanced",
                early_stopping=True,
                validation_fraction=0.15,
                random_state=cfg.random_state,
            ),
            {
                "max_iter": [120, 200],
                "max_depth": [4, 6, 8],
                "learning_rate": [0.03, 0.06, 0.1],
                "min_samples_leaf": [15, 30],
                "l2_regularization": [0.0, 0.5, 1.5],
            },
            5,
        ),
    }

    comparison_results: list[dict[str, Any]] = []
    trained_supervised: dict[str, dict[str, Any]] = {}
    X_train_val = np.vstack([X_train, X_val])
    y_train_val = np.concatenate([y_train, y_val])
    trained_dir = cfg.models_dir / "trained" / dataset_type
    if save_individual_models:
        trained_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "imputer": imputer,
                "feature_transformer": transformer,
                "feature_names": feature_names,
                "numeric_cols": num_cols,
                "categorical_cols": cat_cols,
            },
            trained_dir / "preprocessing_pipeline.joblib",
        )

    for model_name, (estimator, param_grid, n_iter) in supervised_specs.items():
        t_start = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_grid,
            n_iter=min(n_iter, int(np.prod([len(v) for v in param_grid.values()]))),
            scoring="average_precision",  # Optimize PR-AUC, NOT accuracy
            cv=cv,
            random_state=cfg.random_state,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_est = search.best_estimator_
        train_seconds = round(float(time.perf_counter() - t_start), 3)
        # Extract underlying classifier if wrapped in ImbPipeline for SHAP compatibility
        base_clf = best_est.named_steps["clf"] if isinstance(best_est, ImbPipeline) else best_est

        val_probs = np.asarray(best_est.predict_proba(X_val_select)[:, 1], dtype=np.float64)
        test_probs = np.asarray(best_est.predict_proba(X_test)[:, 1], dtype=np.float64)

        opt_thr = find_optimal_f1_threshold(y_val_select, val_probs, max_fpr=0.04)
        val_metrics = compute_classification_metrics(y_val_select, val_probs, threshold=opt_thr, is_calibrated=False)
        test_metrics = compute_classification_metrics(y_test, test_probs, threshold=opt_thr, is_calibrated=False)
        temporal_val = evaluate_temporal_expanding_validation(
            best_est, X_train_val, y_train_val, n_folds=3, is_supervised=True
        )

        model_slug = model_name.lower().replace(" ", "_")
        saved_artifact_path = None
        if save_individual_models:
            artifact_file = trained_dir / f"{model_slug}.joblib"
            joblib.dump(best_est, artifact_file)
            saved_artifact_path = str(artifact_file)

        model_config = {
            "algorithm": type(base_clf).__name__,
            "imbalance_strategy": "SMOTE" if isinstance(best_est, ImbPipeline) else "Class Weighting",
            "search_space": {str(k): [str(x) for x in v] for k, v in param_grid.items()},
            "best_params": {str(k): str(v) for k, v in search.best_params_.items()},
            "cv_folds": effective_cv_folds,
            "optimization_metric": "average_precision",
            "decision_threshold": round(float(opt_thr), 5),
            "n_features": len(feature_names),
            "random_state": cfg.random_state,
        }

        run_record = {
            "model_name": model_name,
            "model_family": "supervised",
            "imbalance_strategy": model_config["imbalance_strategy"],
            "best_params": model_config["best_params"],
            "model_config": model_config,
            "training_time_seconds": train_seconds,
            "cv_pr_auc": round(float(search.best_score_), 5),
            "temporal_validation": temporal_val,
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "saved_artifact_path": saved_artifact_path,
        }
        comparison_results.append(run_record)
        trained_supervised[model_name] = {
            "fitted_model": best_est,
            "base_classifier": base_clf,
            "val_probs": val_probs,
            "test_probs": test_probs,
            "threshold": opt_thr,
            "record": run_record,
        }

        with mlflow.start_run(run_name=f"SentinelAI_{model_name.replace(' ', '_')}") as run_obj:
            run_record["mlflow_run_id"] = run_obj.info.run_id
            mlflow.log_param("model_family", "supervised")
            mlflow.log_param("dataset_name", metadata.dataset_name)
            mlflow.log_param("is_synthetic", metadata.is_synthetic)
            mlflow.log_param("imbalance_strategy", run_record["imbalance_strategy"])
            mlflow.log_param("training_time_seconds", train_seconds)
            for pk, pv in search.best_params_.items():
                mlflow.log_param(pk, pv)
            mlflow.log_metrics(
                {
                    "cv_pr_auc": float(search.best_score_),
                    "training_time_seconds": train_seconds,
                    "test_precision": test_metrics["precision"],
                    "test_recall": test_metrics["recall"],
                    "test_f1": test_metrics["f1_score"],
                    "test_roc_auc": test_metrics["roc_auc"],
                    "test_pr_auc": test_metrics["pr_auc"],
                    "test_fpr": test_metrics["false_positive_rate"],
                    "test_brier": test_metrics["brier_score"],
                    "test_ece": test_metrics["ece"],
                }
            )

    # 6. Train, Tune (on Val PR-AUC) & Evaluate Unsupervised Anomaly Detection Models
    contamination_est = float(np.clip(fraud_prevalence, 0.01, 0.10))
    X_train_normal = X_train[y_train == 0]
    lof_train_slice = X_train_normal[: min(5000, len(X_train_normal))]

    unsupervised_models: dict[str, Any] = {}
    unsup_timings: dict[str, float] = {}
    unsup_params_map: dict[str, dict[str, Any]] = {}

    # Tune Isolation Forest on validation_select PR-AUC (CPU-friendly grid, capped max_samples)
    t_if = time.perf_counter()
    best_if_model, best_if_pr, best_if_params = None, -1.0, {}
    for n_est in (150, 200):
        for max_s in sorted({min(512, len(X_train)), min(1024, len(X_train))}):
            cand = IsolationForest(
                n_estimators=n_est,
                contamination=contamination_est,
                max_samples=max_s,
                random_state=cfg.random_state,
                n_jobs=4,
            ).fit(X_train)
            val_sc, _, _ = _score_unsupervised_model(cand, X_val_select, X_test)
            pr_v = compute_classification_metrics(y_val_select, val_sc, threshold=0.5)["pr_auc"]
            if pr_v > best_if_pr:
                best_if_pr = pr_v
                best_if_model = cand
                best_if_params = {"n_estimators": n_est, "max_samples": max_s, "contamination": round(contamination_est, 4)}
    unsupervised_models["Isolation Forest"] = best_if_model
    unsup_timings["Isolation Forest"] = round(float(time.perf_counter() - t_if), 3)
    unsup_params_map["Isolation Forest"] = best_if_params

    # Tune Local Outlier Factor (novelty=True) on validation PR-AUC
    t_lof = time.perf_counter()
    best_lof_model, best_lof_pr, best_lof_params = None, -1.0, {}
    for n_nb in (15, 25, 35):
        cand_lof = LocalOutlierFactor(
            n_neighbors=min(n_nb, max(len(lof_train_slice) - 1, 2)),
            contamination=contamination_est,
            novelty=True,
            n_jobs=4,
        ).fit(lof_train_slice)
        val_sc, _, _ = _score_unsupervised_model(cand_lof, X_val_select, X_test)
        pr_v = compute_classification_metrics(y_val_select, val_sc, threshold=0.5)["pr_auc"]
        if pr_v > best_lof_pr:
            best_lof_pr = pr_v
            best_lof_model = cand_lof
            best_lof_params = {"n_neighbors": n_nb, "novelty": True, "contamination": round(contamination_est, 4)}
    unsupervised_models["Local Outlier Factor"] = best_lof_model
    unsup_timings["Local Outlier Factor"] = round(float(time.perf_counter() - t_lof), 3)
    unsup_params_map["Local Outlier Factor"] = best_lof_params

    anomaly_bounds_map: dict[str, dict[str, float]] = {}
    for unsup_name, unsup_model in unsupervised_models.items():
        val_scores, test_scores, bounds = _score_unsupervised_model(
            unsup_model, X_val_select, X_test
        )
        anomaly_bounds_map[unsup_name] = bounds
        opt_thr = find_optimal_f1_threshold(y_val_select, val_scores, max_fpr=0.06)
        val_metrics = compute_classification_metrics(y_val_select, val_scores, threshold=opt_thr, is_calibrated=False)
        test_metrics = compute_classification_metrics(y_test, test_scores, threshold=opt_thr, is_calibrated=False)
        temporal_val = evaluate_temporal_expanding_validation(
            unsup_model, X_train_val, y_train_val, n_folds=3, is_supervised=False
        )

        model_slug = unsup_name.lower().replace(" ", "_")
        saved_artifact_path = None
        if save_individual_models:
            artifact_file = trained_dir / f"{model_slug}.joblib"
            joblib.dump(unsup_model, artifact_file)
            saved_artifact_path = str(artifact_file)

        unsup_cfg = {
            "algorithm": type(unsup_model).__name__,
            "imbalance_strategy": "Novelty / Anomaly Detection",
            "best_params": unsup_params_map[unsup_name],
            "decision_threshold": round(float(opt_thr), 5),
            "n_features": len(feature_names),
            "random_state": cfg.random_state,
        }

        unsup_record = {
            "model_name": unsup_name,
            "model_family": "unsupervised",
            "imbalance_strategy": "Novelty / Anomaly Detection",
            "best_params": unsup_params_map[unsup_name],
            "model_config": unsup_cfg,
            "training_time_seconds": unsup_timings[unsup_name],
            "cv_pr_auc": None,
            "temporal_validation": temporal_val,
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "saved_artifact_path": saved_artifact_path,
        }
        comparison_results.append(unsup_record)

        with mlflow.start_run(run_name=f"SentinelAI_{unsup_name.replace(' ', '_')}") as unsup_run:
            unsup_record["mlflow_run_id"] = unsup_run.info.run_id
            mlflow.log_param("model_family", "unsupervised")
            mlflow.log_param("contamination", contamination_est)
            mlflow.log_param("training_time_seconds", unsup_timings[unsup_name])
            mlflow.log_metrics(
                {
                    "training_time_seconds": unsup_timings[unsup_name],
                    "test_precision": test_metrics["precision"],
                    "test_recall": test_metrics["recall"],
                    "test_f1": test_metrics["f1_score"],
                    "test_roc_auc": test_metrics["roc_auc"],
                    "test_pr_auc": test_metrics["pr_auc"],
                    "test_fpr": test_metrics["false_positive_rate"],
                }
            )

    # 7. Select Best Supervised Model Strictly by Validation PR-AUC (Never Accuracy)
    best_name = max(
        trained_supervised.keys(),
        key=lambda name: trained_supervised[name]["record"]["validation_metrics"]["pr_auc"],
    )
    best_entry = trained_supervised[best_name]
    best_base_clf = best_entry["base_classifier"]

    # 8. Probability Calibration (Disjoint OOF Platt vs Isotonic Auto-Selection on val_cal)
    calibrated_clf, cal_method, cal_oof_report = _select_and_fit_calibrator(
        best_base_clf, X_val_cal, y_val_cal, random_state=cfg.random_state
    )

    cal_val_probs = np.asarray(calibrated_clf.predict_proba(X_val_cal)[:, 1], dtype=np.float64)
    cal_test_probs = np.asarray(calibrated_clf.predict_proba(X_test)[:, 1], dtype=np.float64)
    cal_threshold = find_optimal_f1_threshold(y_val_cal, cal_val_probs, max_fpr=0.04)

    cal_test_metrics = compute_classification_metrics(
        y_test, cal_test_probs, threshold=cal_threshold, is_calibrated=True
    )

    # Fit compact shadow challenger (LightGBM or XGBoost, < 1 MB) for real disagreement tracking
    shadow_name = "LightGBM" if best_name != "LightGBM" and "LightGBM" in trained_supervised else "XGBoost"
    if shadow_name not in trained_supervised:
        shadow_name = next((n for n in trained_supervised if n != best_name), best_name)
    shadow_base_clf = trained_supervised[shadow_name]["base_classifier"]
    shadow_calibrated_clf, shadow_cal_method, _ = _select_and_fit_calibrator(
        shadow_base_clf, X_val_cal, y_val_cal, random_state=cfg.random_state
    )
    shadow_test_probs = np.asarray(shadow_calibrated_clf.predict_proba(X_test)[:, 1], dtype=np.float64)
    shadow_test_metrics = compute_classification_metrics(
        y_test, shadow_test_probs, threshold=cal_threshold, is_calibrated=True
    )

    # Update best supervised model record with calibrated test metrics note
    best_entry["record"]["calibrated_test_metrics"] = cal_test_metrics

    # 9. Compute Real SHAP Global Importance & Build Explainer
    shap_explainer = build_shap_explainer(best_base_clf, X_train)
    global_shap = compute_global_shap_importance(
        shap_explainer, X_test, feature_names, max_samples=min(400, len(X_test))
    )

    # 10. Reference Distribution for Live PSI/KS Data Drift Detection
    reference_stats = build_reference_stats(train_df, num_cols)
    # Add categorical reference proportions for Phase 5 categorical drift monitoring
    reference_stats.setdefault("categorical_features", {})
    for c_col in cat_cols:
        if c_col in train_df.columns:
            vc = train_df[c_col].fillna("unknown").astype(str).value_counts(normalize=True)
            reference_stats["categorical_features"][c_col] = {
                str(k): round(float(v), 6) for k, v in vc.items()
            }

    # 11. Log & Register Winning Calibrated Model in MLflow Model Registry
    model_version_tag = datetime.now(timezone.utc).strftime("v%Y%m%d.%H%M%S")
    with mlflow.start_run(run_name=f"SentinelAI_Champion_{best_name.replace(' ', '_')}") as champ_run:
        mlflow.log_param("champion_algorithm", best_name)
        mlflow.log_param("shadow_algorithm", shadow_name)
        mlflow.log_param("calibration_method", cal_method)
        mlflow.log_param("validation_split_strategy", validation_split_strategy)
        mlflow.log_param("selection_criterion", "validation_select_pr_auc")
        mlflow.log_param("dataset_name", metadata.dataset_name)
        mlflow.log_param("dataset_sha256", dataset_fingerprint["content_sha256"][:16])
        mlflow.log_param("schema_hash", dataset_fingerprint["schema_hash"])
        mlflow.log_param("is_synthetic", metadata.is_synthetic)
        mlflow.log_param("deployment_governance", "validated_baseline_pending_prod_review")
        mlflow.log_metrics(
            {
                "calibrated_test_precision": cal_test_metrics["precision"],
                "calibrated_test_recall": cal_test_metrics["recall"],
                "calibrated_test_f1": cal_test_metrics["f1_score"],
                "calibrated_test_roc_auc": cal_test_metrics["roc_auc"],
                "calibrated_test_pr_auc": cal_test_metrics["pr_auc"],
                "calibrated_test_fpr": cal_test_metrics["false_positive_rate"],
                "calibrated_test_brier": cal_test_metrics["brier_score"],
                "calibrated_test_ece": cal_test_metrics["ece"],
            }
        )

        # Persist JSON artifacts and log to MLflow
        comparison_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "selection_criterion": "validation_pr_auc",
            "validation_split_strategy": validation_split_strategy,
            "champion_model": best_name,
            "shadow_model": shadow_name,
            "model_version": model_version_tag,
            "calibration_method": cal_method,
            "calibration_oof_comparison": cal_oof_report,
            "is_calibrated": True,
            "smote_cv_benchmark": smote_benchmark,
            "dataset_metadata": {
                "dataset_name": metadata.dataset_name,
                "dataset_source": metadata.dataset_source,
                "is_synthetic": metadata.is_synthetic,
                "notes": metadata.notes,
                "cleaning_summary": clean_summary,
                "dataset_fingerprint": dataset_fingerprint,
                "split_sizes": {
                    "train": int(len(train_df)),
                    "validation": int(len(val_df)),
                    "validation_select": int(len(X_val_select)),
                    "validation_cal": int(len(X_val_cal)),
                    "test": int(len(test_df)),
                },
            },
            "models": comparison_results,
            "champion_calibrated_test_metrics": cal_test_metrics,
            "shadow_calibrated_test_metrics": shadow_test_metrics,
        }
        cfg.comparison_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")
        cfg.global_shap_path.write_text(json.dumps(global_shap, indent=2), encoding="utf-8")
        cfg.reference_stats_path.write_text(json.dumps(reference_stats, indent=2), encoding="utf-8")
        cfg.eda_summary_path.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")

        report_out = reports_dir or (ROOT_DIR / "reports" / "models" / dataset_type)
        report_artifacts = generate_model_comparison_report(comparison_payload, report_out)
        comparison_payload["comparison_report"] = report_artifacts
        cfg.comparison_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

        mlflow.log_artifact(str(cfg.comparison_path))
        mlflow.log_artifact(str(cfg.global_shap_path))
        mlflow.log_artifact(str(cfg.reference_stats_path))
        mlflow.log_artifact(str(cfg.eda_summary_path))
        mlflow.log_artifact(report_artifacts["markdown_path"])

        model_info = mlflow.sklearn.log_model(
            sk_model=calibrated_clf,
            name="calibrated_fraud_model",
            registered_model_name=cfg.registered_model_name,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        mlflow_run_id = champ_run.info.run_id
        mlflow_reg_ver = getattr(model_info, "registered_model_version", None)
        comparison_payload["mlflow_run_id"] = mlflow_run_id
        comparison_payload["mlflow_model_version"] = mlflow_reg_ver
        cfg.comparison_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")

    # 12. Save Unified Inference Bundle + Versioned Archive + SHA-256 Integrity Manifest
    if dataset_type == "operational":
        bundle = {
            "best_model_name": best_name,
            "model_version": model_version_tag,
            "algorithm": type(best_base_clf).__name__,
            "mlflow_run_id": mlflow_run_id,
            "calibrated_model": calibrated_clf,
            "base_model": best_base_clf,
            "shadow_model_name": shadow_name,
            "shadow_calibrated_model": shadow_calibrated_clf,
            "shadow_base_model": shadow_base_clf,
            "shadow_calibration_method": shadow_cal_method,
            "anomaly_model": unsupervised_models["Isolation Forest"],
            "anomaly_score_bounds": anomaly_bounds_map["Isolation Forest"],
            "feature_transformer": transformer,
            "imputer": imputer,
            "shap_explainer": shap_explainer,
            "feature_names": feature_names,
            "decision_threshold": cal_threshold,
            "is_calibrated": True,
            "calibration_method": cal_method,
            "best_model_metrics": cal_test_metrics,
            "shadow_model_metrics": shadow_test_metrics,
            "dataset_metadata": {
                "dataset_name": metadata.dataset_name,
                "dataset_source": metadata.dataset_source,
                "is_synthetic": metadata.is_synthetic,
                "notes": metadata.notes,
                "dataset_fingerprint": dataset_fingerprint,
            },
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        joblib.dump(bundle, cfg.bundle_path)
        active_manifest = write_bundle_manifest(
            cfg.bundle_path,
            model_version=model_version_tag,
            model_name=best_name,
            algorithm=type(best_base_clf).__name__,
            calibration_method=cal_method,
            mlflow_run_id=mlflow_run_id,
            shadow_model_name=shadow_name,
            dataset_fingerprint=dataset_fingerprint,
        )
        versioned_dir = cfg.models_dir / "versions" / model_version_tag
        versioned_dir.mkdir(parents=True, exist_ok=True)
        versioned_bundle_path = versioned_dir / "sentinel_model_bundle.joblib"
        joblib.dump(bundle, versioned_bundle_path)
        versioned_manifest = write_bundle_manifest(
            versioned_bundle_path,
            model_version=model_version_tag,
            model_name=best_name,
            algorithm=type(best_base_clf).__name__,
            calibration_method=cal_method,
            mlflow_run_id=mlflow_run_id,
            shadow_model_name=shadow_name,
            dataset_fingerprint=dataset_fingerprint,
        )
        comparison_payload["bundle_manifest_path"] = str(active_manifest)
        comparison_payload["versioned_bundle_path"] = str(versioned_bundle_path)
        cfg.comparison_path.write_text(json.dumps(comparison_payload, indent=2), encoding="utf-8")
        with mlflow.start_run(run_id=mlflow_run_id):
            mlflow.log_artifact(str(versioned_bundle_path), artifact_path="inference_bundle")
            mlflow.log_artifact(str(versioned_manifest), artifact_path="inference_bundle")
            mlflow.set_tag("versioned_bundle_path", versioned_bundle_path.as_posix())
            mlflow.set_tag("approval_status", "validated_candidate")

    return comparison_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate SentinelAI fraud detection models.")
    parser.add_argument(
        "--dataset",
        choices=["operational", "creditcard", "ieee_cis"],
        default="operational",
        help="Dataset adapter to train on.",
    )
    parser.add_argument("--path", type=Path, default=None, help="Optional CSV path.")
    parser.add_argument("--identity-path", type=Path, default=None, help="Optional IEEE-CIS identity CSV path.")
    parser.add_argument("--n-synthetic", type=int, default=20000, help="Synthetic demo row count.")
    args = parser.parse_args()

    result = run_training_pipeline(
        dataset_type=args.dataset,
        dataset_path=args.path,
        identity_path=args.identity_path,
        n_synthetic=args.n_synthetic,
    )
    print(json.dumps(
        {
            "champion_model": result["champion_model"],
            "model_version": result["model_version"],
            "champion_calibrated_test_metrics": {
                k: v for k, v in result["champion_calibrated_test_metrics"].items() if k != "curves"
            },
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
