"""Unit tests for Phase 3 Preprocessing Pipeline, Feature Engineering, Selection & SMOTE-in-CV."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ml.data.generator import generate_synthetic_transactions
from ml.features.engineering import (
    TrainFitGroupAndFrequencyEncoder,
    add_transaction_time_and_amount_features,
)
from ml.features.selection import TrainFitFeatureSelector
from ml.preprocessing.imbalance import (
    compute_class_imbalance_stats,
    evaluate_smote_strictly_inside_cv,
)
from ml.preprocessing.outliers import TrainFitOutlierHandler
from ml.preprocessing.pipeline_runner import (
    FraudPreprocessingPipeline,
    chronological_split,
    run_preprocessing_workflow,
)


def test_time_amount_and_frequency_feature_engineering() -> None:
    df_cc = pd.DataFrame(
        {
            "Time": [3600.0, 86400.0 + 7200.0],
            "Amount": [100.0, 3.50],
            **{f"V{i}": [0.1, -0.2] for i in range(1, 29)},
            "Class": [0, 1],
        }
    )
    out_cc = add_transaction_time_and_amount_features(df_cc, "creditcard")
    assert out_cc.loc[0, "is_round_amount"] == 1
    assert out_cc.loc[1, "is_round_amount"] == 0
    assert out_cc.loc[1, "is_micro_amount"] == 1
    assert out_cc.loc[0, "hour_of_day"] == 1
    assert out_cc.loc[1, "day_index"] == 1
    assert "pca_l2_norm" in out_cc.columns
    assert out_cc.loc[0, "hour_sin"] ** 2 + out_cc.loc[0, "hour_cos"] ** 2 == pytest.approx(1.0)

    train_ieee = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [100, 200, 300, 400],
            "TransactionAmt": [50.0, 150.0, 50.0, 100.0],
            "ProductCD": ["W", "W", "C", "W"],
            "card1": [1001, 1001, 2002, 1001],
            "P_emaildomain": ["gmail.com", "gmail.com", "yahoo.com", None],
            "R_emaildomain": ["gmail.com", None, "yahoo.com", None],
            "DeviceInfo": ["Windows", None, "iOS", None],
            "isFraud": [0, 0, 1, 0],
        }
    )
    step1 = add_transaction_time_and_amount_features(train_ieee, "ieee_cis")
    assert step1.loc[0, "email_domain_match"] == 1
    assert step1.loc[1, "has_device_info"] == 0

    freq_enc = TrainFitGroupAndFrequencyEncoder(
        freq_columns=["card1", "ProductCD"], group_col="ProductCD", amount_col="TransactionAmt"
    )
    freq_enc.fit(step1)
    test_ieee = pd.DataFrame(
        {
            "TransactionID": [5],
            "TransactionDT": [500],
            "TransactionAmt": [200.0],
            "ProductCD": ["UNKNOWN_PROD"],
            "card1": [99999],  # unseen in train
        }
    )
    transformed = freq_enc.transform(test_ieee)
    assert transformed.loc[0, "card1_freq"] == 0.0
    assert transformed.loc[0, "TransactionAmt_vs_ProductCD_ratio"] > 0.0


def test_train_only_outlier_handler_does_not_leak_test_extremes() -> None:
    train_df = pd.DataFrame({"amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]})
    test_df = pd.DataFrame({"amount": [25.0, 50000.0]})

    handler = TrainFitOutlierHandler(columns=["amount"], iqr_factor=1.5, clip_quantile=0.95)
    handler.fit(train_df)
    out = handler.transform(test_df)

    assert out.loc[0, "amount_is_outlier"] == 0
    assert out.loc[1, "amount_is_outlier"] == 1
    assert out.loc[1, "amount"] <= handler.bounds_["amount"]["clip_high"]


def test_train_only_feature_selector_drops_constant_and_collinear() -> None:
    rng = np.random.default_rng(7)
    n = 200
    y = (rng.random(n) < 0.25).astype(int)
    signal = y * 2.0 + rng.normal(0, 0.2, size=n)
    df = pd.DataFrame(
        {
            "signal": signal,
            "duplicate_collinear": signal * 3.0 + 1.0,  # perfectly collinear
            "constant_zero": np.zeros(n),
            "noise": rng.normal(0, 1.0, size=n),
        }
    )
    selector = TrainFitFeatureSelector(correlation_threshold=0.98, random_state=7)
    selector.fit(df, y)
    assert "constant_zero" in selector.dropped_low_variance_
    assert "duplicate_collinear" in selector.dropped_collinear_
    assert "signal" in selector.selected_features_
    arr = selector.transform(df)
    assert arr.shape == (n, len(selector.selected_features_))


def test_smote_runs_strictly_inside_cv_folds_leaving_val_imbalanced() -> None:
    rng = np.random.default_rng(42)
    n = 400
    y = np.array([0] * 360 + [1] * 40)
    X = rng.normal(size=(n, 6))
    X[y == 1] += 1.8

    imbalance = compute_class_imbalance_stats(y)
    assert imbalance["positive_fraud"] == 40
    assert imbalance["imbalance_ratio"] == 9.0

    cv_rep = evaluate_smote_strictly_inside_cv(
        estimator=LogisticRegression(max_iter=500, random_state=42),
        X_train=X,
        y_train=y,
        n_splits=4,
        sampling_strategy=0.35,
    )
    assert len(cv_rep["folds"]) == 4
    # Each validation fold must preserve original ~10 positives (40 / 4), never oversampled
    for fold in cv_rep["folds"]:
        assert fold["val_fold_rows"] == 100
        assert fold["val_fold_positives"] == 10


def test_preprocessing_pipeline_save_load_and_reproducibility(tmp_path: Path) -> None:
    raw = generate_synthetic_transactions(n_transactions=800, n_customers=30, seed=101)
    pipe = FraudPreprocessingPipeline(dataset_type="operational", max_features=18, random_state=101)
    base_df, clean_stats = pipe.prepare_base_features(raw)
    assert clean_stats["cleaned_rows"] <= len(raw)

    train_df, val_df, test_df = chronological_split(base_df, target_col="is_fraud")
    assert train_df["timestamp"].max() <= val_df["timestamp"].min()
    assert val_df["timestamp"].max() <= test_df["timestamp"].min()

    pipe.fit(train_df)
    X_test_1 = pipe.transform(test_df)

    saved_path = pipe.save(tmp_path / "op_prep.joblib")
    reloaded = FraudPreprocessingPipeline.load(saved_path)
    X_test_2 = reloaded.transform(test_df)

    np.testing.assert_allclose(X_test_1, X_test_2, rtol=0, atol=0)
    assert X_test_1.shape == (len(test_df), len(reloaded.selected_feature_names_))


def test_preprocessing_cli_workflow_generates_saved_pipeline_and_manifest(tmp_path: Path) -> None:
    manifest = run_preprocessing_workflow(
        dataset_type="creditcard",
        n_synthetic=1500,
        max_features=15,
        output_dir=tmp_path / "prep_out",
    )
    assert Path(manifest["saved_pipeline_path"]).exists()
    assert (tmp_path / "prep_out" / "creditcard_manifest.json").exists()
    assert manifest["output_shapes"]["X_train"][1] <= 15
    assert manifest["smote_in_cv_verification"]["mean_pr_auc"] > 0.5


def test_operational_features_preserve_train_inference_consistency() -> None:
    t0 = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
    rows = [
        {
            "transaction_id": f"TX-{i}",
            "customer_id": "CUST-A",
            "amount": 50.0 + i * 5.0,
            "timestamp": t0 + timedelta(hours=i * 3),
            "merchant_id": "MRC-RET-01",
            "merchant_category": "retail",
            "payment_method": "credit_card",
            "device_info": "iPhone 15",
            "device_type": "mobile",
            "location": "New York, US",
            "ip_address": "198.51.10.1",
            "tx_status": "completed",
            "is_fraud": 0 if i < 9 else 1,
        }
        for i in range(12)
    ]
    df = pd.DataFrame(rows)
    pipe = FraudPreprocessingPipeline(dataset_type="operational", max_features=15)
    base_df, _ = pipe.prepare_base_features(df)
    pipe.fit(base_df.iloc[:8])
    out_batch = pipe.transform_to_dataframe(base_df.iloc[8:])
    out_single = pipe.transform_to_dataframe(base_df.iloc[[8]])
    np.testing.assert_allclose(out_batch.iloc[0].to_numpy(), out_single.iloc[0].to_numpy())
