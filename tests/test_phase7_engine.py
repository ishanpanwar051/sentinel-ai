"""Unit and integration tests for Phase 7 Central Fraud Detection Engine, Scorer, Decision Engine & PredictionService."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ml.config import MLConfig
from ml.inference.decision_engine import FraudDecisionEngine
from ml.inference.risk_engine import FraudInferenceEngine, ModelLoadError
from ml.inference.scoring import RISK_SCORE_DISCLAIMER, RiskScorer, classify_risk_category
from ml.inference.service import PredictionService, TransactionValidationError


def test_risk_scorer_bands_confidence_and_probability_disclaimer() -> None:
    scorer = RiskScorer()

    low = scorer.score(fraud_probability=0.05, anomaly_score=0.10, has_customer_history=True)
    assert 0 <= low["risk_score"] <= 29
    assert low["risk_category"] == "Low Risk"
    assert low["risk_score_is_calibrated_probability"] is False
    assert low["risk_score_note"] == RISK_SCORE_DISCLAIMER
    assert low["confidence_band"] == "High Confidence"

    med = scorer.score(fraud_probability=0.48, anomaly_score=0.55, has_customer_history=True)
    assert 30 <= med["risk_score"] <= 69
    assert med["risk_category"] == "Medium Risk"

    high = scorer.score(fraud_probability=0.92, anomaly_score=0.88, has_customer_history=True)
    assert 70 <= high["risk_score"] <= 100
    assert high["risk_category"] == "High Risk"

    # Cold-start customer receives lower confidence than identical scores with history
    high_cold = scorer.score(fraud_probability=0.92, anomaly_score=0.88, has_customer_history=False)
    assert high_cold["prediction_confidence"] < high["prediction_confidence"]

    assert classify_risk_category(29) == "Low Risk"
    assert classify_risk_category(30) == "Medium Risk"
    assert classify_risk_category(69) == "Medium Risk"
    assert classify_risk_category(70) == "High Risk"


def test_decision_engine_thresholds_and_human_gated_blocking() -> None:
    decider = FraudDecisionEngine(default_probability_threshold=0.50)

    d_low = decider.decide(
        fraud_probability=0.08,
        risk_score=10,
        risk_category="Low Risk",
        anomaly_score=0.12,
        behavioural_deviations=[],
    )
    assert d_low["recommended_action"] == "APPROVE"
    assert d_low["requires_human_approval"] is False
    assert d_low["auto_block_executed"] is False

    d_med = decider.decide(
        fraud_probability=0.42,
        risk_score=46,
        risk_category="Medium Risk",
        anomaly_score=0.68,
        behavioural_deviations=["New device usage"],
    )
    assert d_med["recommended_action"] == "FLAG_FOR_HUMAN_REVIEW"
    assert d_med["requires_human_approval"] is True
    assert d_med["is_fraud_predicted"] is False

    # Lower threshold override flags the same medium transaction as Fraud
    d_strict = decider.decide(
        fraud_probability=0.42,
        risk_score=46,
        risk_category="Medium Risk",
        anomaly_score=0.68,
        behavioural_deviations=["New device usage"],
        threshold_override=0.35,
    )
    assert d_strict["is_fraud_predicted"] is True
    assert d_strict["recommended_action"] == "RECOMMEND_SIMULATED_BLOCK"
    assert d_strict["auto_block_executed"] is False
    assert d_strict["threshold_used"] == 0.35


def test_prediction_service_validation_and_error_handling(tmp_path: Path) -> None:
    # Missing model bundle raises FileNotFoundError
    missing_svc = PredictionService(bundle_path=tmp_path / "does_not_exist.joblib")
    with pytest.raises(FileNotFoundError):
        missing_svc.ensure_ready()

    # Corrupted model bundle raises ModelLoadError
    bad_bundle = tmp_path / "bad_bundle.joblib"
    bad_bundle.write_text("corrupted-not-a-pickle", encoding="utf-8")
    corrupt_engine = FraudInferenceEngine(bundle_path=bad_bundle)
    with pytest.raises(ModelLoadError):
        corrupt_engine.load()

    # Invalid input payload raises TransactionValidationError
    svc = PredictionService()
    with pytest.raises(TransactionValidationError):
        svc.predict(
            {
                "transaction_id": "T1",
                "customer_id": "C1",
                "amount": -100.0,
                "merchant_id": "MRC-1",
                "payment_method": "credit_card",
                "device_info": "iPhone",
                "location": "New York, US",
                "ip_address": "198.51.10.1",
            }
        )


def test_prediction_service_end_to_end_and_chronological_batch() -> None:
    cfg = MLConfig()
    if not cfg.bundle_path.exists():
        pytest.skip("Trained model bundle not built yet.")

    svc = PredictionService(config=cfg)
    meta = svc.ensure_ready()
    assert meta["is_calibrated"] is True

    t0 = datetime(2026, 11, 25, 11, 0, tzinfo=timezone.utc)
    txs = [
        {
            "transaction_id": "TX-P7-1",
            "customer_id": "CUST-P7-SEQ",
            "amount": 45.0,
            "timestamp": t0,
            "merchant_id": "MRC-GROC-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.15",
        },
        {
            "transaction_id": "TX-P7-2",
            "customer_id": "CUST-P7-SEQ",
            "amount": 58.0,
            "timestamp": t0 + timedelta(days=1),
            "merchant_id": "MRC-DIN-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.15",
        },
        {
            "transaction_id": "TX-P7-3",
            "customer_id": "CUST-P7-SEQ",
            "amount": 4800.0,
            "timestamp": (t0 + timedelta(days=2)).replace(hour=3),
            "merchant_id": "MRC-CRP-01",
            "payment_method": "crypto_gateway",
            "device_info": "Headless Chromium / Automated",
            "location": "Lagos, NG",
            "ip_address": "198.19.40.99",
            "failed_attempts_last_24h": 4,
        },
    ]

    results = svc.predict_batch(txs)
    assert len(results) == 3

    # First tx has cold-start customer (no history), second & third have real prior history
    assert results[0]["behavioural_analysis"]["behavioural_analysis_available"] is False
    assert results[1]["behavioural_analysis"]["behavioural_analysis_available"] is True
    assert results[1]["risk_category"] == "Low Risk"

    # Third tx sees prior 2 txs and triggers High Risk + Simulated Block recommendation + SHAP drivers
    r3 = results[2]
    assert r3["behavioural_analysis"]["behavioural_analysis_available"] is True
    assert r3["behavioural_analysis"]["current_signals"]["is_new_device"] is True
    assert r3["behavioural_analysis"]["current_signals"]["is_new_location"] is True
    assert r3["risk_score"] >= 70
    assert r3["risk_category"] == "High Risk"
    assert r3["risk_score_is_calibrated_probability"] is False
    assert r3["decision"]["recommended_action"] == "RECOMMEND_SIMULATED_BLOCK"
    assert r3["decision"]["auto_block_executed"] is False
    assert len(r3["shap_explanation"]["positive_contributions"]) > 0
