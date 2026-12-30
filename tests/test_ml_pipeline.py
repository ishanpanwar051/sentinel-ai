"""Automated unit & integration tests for SentinelAI ML pipeline, SHAP, and risk scoring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ml.config import MLConfig
from ml.data.generator import generate_synthetic_transactions
from ml.data.validation import validate_dataframe
from ml.evaluation.drift import build_reference_stats, compute_feature_drift
from ml.evaluation.metrics import compute_classification_metrics
from ml.features.behavioural import (
    compute_behavioural_features_for_tx,
    extract_causal_behavioural_features,
)
from ml.inference.risk_engine import FraudInferenceEngine, classify_risk_category
from ml.preprocessing.cleaner import LeakageFreeImputer, clean_operational_dataframe


def test_dataset_validation_rejects_bad_schema_and_negative_amounts() -> None:
    bad_df = pd.DataFrame([{"transaction_id": "T1", "amount": -50.0}])
    report = validate_dataframe(bad_df, "operational")
    assert not report.is_valid
    assert any("Missing required columns" in e for e in report.errors)
    assert any("negative values" in e for e in report.errors)


def test_cleaning_removes_duplicates_and_sorts_chronologically() -> None:
    df = generate_synthetic_transactions(n_transactions=250, n_customers=15, seed=7)
    cleaned, summary = clean_operational_dataframe(df)
    assert summary["duplicates_or_invalid_removed"] >= 0
    assert cleaned["transaction_id"].is_unique
    assert cleaned["timestamp"].is_monotonic_increasing


def test_leakage_free_imputer_learns_only_from_train() -> None:
    train_df = pd.DataFrame({"amount": [10.0, 20.0, 30.0], "payment_method": ["credit_card", "credit_card", "debit_card"]})
    test_df = pd.DataFrame({"amount": [np.nan, 9999.0], "payment_method": [None, "wire_transfer"]})
    imputer = LeakageFreeImputer(numeric_cols=["amount"], categorical_cols=["payment_method"])
    imputer.fit(train_df)
    transformed = imputer.transform(test_df)
    assert transformed.loc[0, "amount"] == pytest.approx(20.0)
    assert transformed.loc[0, "payment_method"] == "credit_card"


def test_causal_behavioural_features_have_zero_future_leakage() -> None:
    t0 = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)
    base_rows = [
        {
            "transaction_id": "T1",
            "customer_id": "C1",
            "amount": 50.0,
            "timestamp": t0,
            "merchant_id": "MRC-RET-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15",
            "location": "New York, US",
            "ip_address": "198.51.10.1",
            "tx_status": "completed",
            "is_fraud": 0,
        },
        {
            "transaction_id": "T2",
            "customer_id": "C1",
            "amount": 75.0,
            "timestamp": t0 + timedelta(hours=2),
            "merchant_id": "MRC-RET-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15",
            "location": "New York, US",
            "ip_address": "198.51.10.1",
            "tx_status": "completed",
            "is_fraud": 0,
        },
    ]
    df1 = pd.DataFrame(base_rows)
    df2 = pd.DataFrame(
        base_rows
        + [
            {
                "transaction_id": "T3",
                "customer_id": "C1",
                "amount": 50000.0,
                "timestamp": t0 + timedelta(hours=4),
                "merchant_id": "MRC-CRP-01",
                "payment_method": "crypto_gateway",
                "device_info": "Headless Bot",
                "location": "Lagos, NG",
                "ip_address": "198.19.40.9",
                "tx_status": "failed",
                "is_fraud": 1,
            }
        ]
    )
    f1 = extract_causal_behavioural_features(df1)
    f2 = extract_causal_behavioural_features(df2)
    pd.testing.assert_series_equal(f1.iloc[0], f2.iloc[0])
    pd.testing.assert_series_equal(f1.iloc[1], f2.iloc[1])


def test_cold_start_behavioural_analysis_is_explicitly_unavailable() -> None:
    tx = {
        "transaction_id": "T-COLD",
        "customer_id": "CUST-NEW",
        "amount": 420.0,
        "timestamp": datetime(2026, 11, 5, 14, 0, tzinfo=timezone.utc),
        "merchant_id": "MRC-RET-01",
        "payment_method": "credit_card",
        "device_info": "Chrome / macOS",
        "location": "Toronto, CA",
        "ip_address": "192.0.2.10",
    }
    feats, report = compute_behavioural_features_for_tx(tx, state=None)
    assert feats["has_customer_history"] == 0
    assert feats["is_new_device"] == 0
    assert feats["is_new_location"] == 0
    assert report["behavioural_analysis_available"] is False
    assert report["status"] == "UNAVAILABLE_NO_HISTORY"
    assert report["baseline"]["avg_amount"] is None


def test_risk_category_boundaries() -> None:
    cfg = MLConfig()
    assert classify_risk_category(0, cfg) == "Low Risk"
    assert classify_risk_category(29, cfg) == "Low Risk"
    assert classify_risk_category(30, cfg) == "Medium Risk"
    assert classify_risk_category(69, cfg) == "Medium Risk"
    assert classify_risk_category(70, cfg) == "High Risk"
    assert classify_risk_category(100, cfg) == "High Risk"


def test_metrics_computation_handles_imbalance() -> None:
    y_true = np.array([0] * 95 + [1] * 5)
    y_prob = np.array([0.05] * 93 + [0.6, 0.7] + [0.85, 0.9, 0.8, 0.75, 0.3])
    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5, is_calibrated=True)
    assert metrics["confusion_matrix"] == {"tn": 93, "fp": 2, "fn": 1, "tp": 4}
    assert metrics["precision"] == pytest.approx(4 / 6, abs=1e-4)
    assert metrics["recall"] == pytest.approx(4 / 5, abs=1e-4)
    assert metrics["false_positive_rate"] == pytest.approx(2 / 95, abs=1e-4)
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0


def test_drift_detection_detects_shifted_distribution() -> None:
    rng = np.random.default_rng(123)
    ref_df = pd.DataFrame(
        {
            "amount": rng.normal(80.0, 20.0, size=600),
            "tx_count_last_1h": rng.poisson(0.5, size=600),
        }
    )
    ref_stats = build_reference_stats(ref_df, ["amount", "tx_count_last_1h"])

    same_live = pd.DataFrame(
        {
            "amount": rng.normal(80.5, 20.0, size=350),
            "tx_count_last_1h": rng.poisson(0.5, size=350),
        }
    )
    ok_report = compute_feature_drift(ref_stats, same_live)
    assert ok_report["status"] == "OK"

    shifted_live = pd.DataFrame(
        {
            "amount": rng.normal(950.0, 50.0, size=100),
            "tx_count_last_1h": rng.poisson(8.0, size=100),
        }
    )
    drift_report = compute_feature_drift(ref_stats, shifted_live)
    assert drift_report["status"] == "DRIFT_DETECTED"
    assert "amount" in drift_report["drifted_features"]


def test_public_dataset_adapters_honest_provenance(tmp_path) -> None:
    from ml.data.adapters import CreditCardDatasetAdapter, IEEECISDatasetAdapter

    # Mini synthetic creditcard CSV exercising adapter schema & honest provenance
    rng = np.random.default_rng(42)
    n = 60
    cc_data = {f"V{i}": rng.normal(size=n) for i in range(1, 29)}
    cc_data["Time"] = np.arange(n, dtype=float) * 10.0
    cc_data["Amount"] = rng.uniform(5.0, 500.0, size=n)
    cc_data["Class"] = [1] * 12 + [0] * (n - 12)
    cc_path = tmp_path / "creditcard.csv"
    pd.DataFrame(cc_data).to_csv(cc_path, index=False)

    _, meta_cc, rep_cc = CreditCardDatasetAdapter().load(cc_path)
    assert rep_cc.is_valid
    assert not meta_cc.is_synthetic
    assert "customer_id" in meta_cc.unavailable_operational_fields
    assert "device_info" in meta_cc.unavailable_operational_fields
    assert all(v == "public_dataset" for v in meta_cc.feature_provenance.values())

    ieee_data = {
        "TransactionID": np.arange(1, n + 1),
        "isFraud": [1] * 12 + [0] * (n - 12),
        "TransactionDT": np.arange(n) * 60,
        "TransactionAmt": rng.uniform(10.0, 600.0, size=n),
        "ProductCD": ["W"] * n,
    }
    ieee_path = tmp_path / "train_transaction.csv"
    pd.DataFrame(ieee_data).to_csv(ieee_path, index=False)

    _, meta_ieee, rep_ieee = IEEECISDatasetAdapter().load(ieee_path)
    assert rep_ieee.is_valid
    assert "ip_address" in meta_ieee.unavailable_operational_fields


def test_trained_inference_engine_and_shap_explanations() -> None:
    cfg = MLConfig()
    if not cfg.bundle_path.exists():
        pytest.skip("Trained model bundle not yet built.")

    engine = FraudInferenceEngine(cfg.bundle_path, cfg)
    now = datetime(2026, 11, 12, 14, 0, tzinfo=timezone.utc)
    history = [
        {
            "timestamp": now - timedelta(days=5 - i),
            "amount": 48.0 + i * 4.0,
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.22",
            "tx_status": "completed",
        }
        for i in range(5)
    ]

    normal_tx = {
        "transaction_id": "TX-TEST-NORM",
        "customer_id": "CUST-TEST",
        "amount": 55.0,
        "timestamp": now,
        "merchant_id": "MRC-GROC-01",
        "payment_method": "credit_card",
        "device_info": "iPhone 15 Pro / iOS 18",
        "location": "New York, US",
        "ip_address": "198.51.10.22",
    }
    norm_res = engine.predict_transaction(normal_tx, customer_history=history)
    assert 0 <= norm_res["risk_score"] <= 100
    assert norm_res["is_probability_calibrated"] is True
    assert norm_res["behavioural_analysis"]["behavioural_analysis_available"] is True
    assert len(norm_res["shap_explanation"]["all_contributions"]) == len(engine.load()["feature_names"])

    suspicious_tx = {
        "transaction_id": "TX-TEST-FRAUD",
        "customer_id": "CUST-TEST",
        "amount": 3850.0,
        "timestamp": now.replace(hour=3),
        "merchant_id": "MRC-CRP-01",
        "payment_method": "crypto_gateway",
        "device_info": "Headless Chromium / Automated",
        "location": "Lagos, NG",
        "ip_address": "198.19.40.99",
        "failed_attempts_last_24h": 3,
    }
    fraud_res = engine.predict_transaction(suspicious_tx, customer_history=history)
    assert fraud_res["risk_score"] > norm_res["risk_score"]
    assert fraud_res["risk_score"] >= 70
    assert fraud_res["risk_category"] == "High Risk"
    assert len(fraud_res["shap_explanation"]["positive_contributions"]) > 0
    assert len(fraud_res["risk_factors"]) > 0
