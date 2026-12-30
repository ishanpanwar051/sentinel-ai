"""Targeted unit tests for Phases 2, 4, 5, and 8 upgrade guarantees."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from backend.app.core.config import Settings
from backend.app.core.security import create_access_token, decode_access_token
from ml.evaluation.drift import compute_feature_drift, detect_concept_drift_page_hinkley
from ml.features.behavioural import build_state_from_history, compute_behavioural_features_for_tx
from ml.inference.scoring import RiskScorer


def test_phase2_adaptive_mad_and_sequential_anomalies_are_causal() -> None:
    t0 = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    history = [
        {"timestamp": t0 - timedelta(days=3), "amount": 50.0, "merchant_id": "MRC-GROC-1", "device_info": "PhoneA", "location": "NYC, US", "ip_address": "10.0.1.5", "tx_status": "completed"},
        {"timestamp": t0 - timedelta(days=2), "amount": 55.0, "merchant_id": "MRC-GROC-1", "device_info": "PhoneA", "location": "NYC, US", "ip_address": "10.0.1.5", "tx_status": "completed"},
        {"timestamp": t0 - timedelta(hours=3), "amount": 60.0, "merchant_id": "MRC-GROC-1", "device_info": "PhoneA", "location": "NYC, US", "ip_address": "10.0.1.5", "tx_status": "completed"},
        {"timestamp": t0 - timedelta(minutes=25), "amount": 120.0, "merchant_id": "MRC-GROC-1", "device_info": "PhoneA", "location": "NYC, US", "ip_address": "10.0.1.5", "tx_status": "failed"},
        {"timestamp": t0 - timedelta(minutes=10), "amount": 250.0, "merchant_id": "MRC-RET-1", "device_info": "PhoneA", "location": "London, UK", "ip_address": "172.16.4.9", "tx_status": "completed"},
    ]
    state = build_state_from_history(history)
    tx = {
        "transaction_id": "TX-SEQ-1",
        "customer_id": "CUST-SEQ",
        "timestamp": t0,
        "amount": 900.0,
        "merchant_id": "MRC-CRP-9",
        "payment_method": "crypto_gateway",
        "device_info": "PhoneA",
        "location": "NYC, US",
        "ip_address": "10.0.1.5",
        "tx_status": "completed",
    }
    _, report = compute_behavioural_features_for_tx(tx, state)
    cs = report["current_signals"]
    assert cs["failed_then_success_retry"] is True
    assert cs["amount_escalation_streak"] is True
    assert cs["rapid_geo_or_ip_change"] is True
    assert cs["is_new_merchant_category"] is True
    assert abs(cs["amount_robust_zscore_mad"]) > 3.0
    assert report["risk_indicators"]["sequential_anomaly_pattern"]["triggered"] is True


def test_phase4_model_disagreement_and_uncertainty() -> None:
    scorer = RiskScorer()
    out_agree = scorer.score(0.90, 0.85, has_customer_history=True, behavioural_risk_score=70, shadow_probability=0.88, shadow_model_name="LightGBM")
    out_disagree = scorer.score(0.90, 0.85, has_customer_history=True, behavioural_risk_score=70, shadow_probability=0.30, shadow_model_name="LightGBM")
    assert out_agree["model_disagreement"]["level"] == "LOW"
    assert out_disagree["model_disagreement"]["level"] == "HIGH"
    assert out_disagree["uncertainty"]["half_width"] > out_agree["uncertainty"]["half_width"]
    assert out_disagree["prediction_confidence"] < out_agree["prediction_confidence"]


def test_phase5_categorical_drift_and_page_hinkley_concept_drift() -> None:
    ref_stats = {
        "features": {},
        "categorical_features": {"payment_method": {"credit_card": 0.90, "crypto_gateway": 0.10}},
    }
    live_df = pd.DataFrame({"payment_method": ["crypto_gateway"] * 20})
    rep = compute_feature_drift(ref_stats, live_df, min_samples=15)
    assert rep["status"] == "DRIFT_DETECTED"
    assert "payment_method" in rep["drifted_features"]
    assert len(rep["categorical_features"]) == 1

    stable = [0.05] * 30
    assert detect_concept_drift_page_hinkley(stable, min_samples=20)["drift_detected"] is False
    shifted = [0.05] * 20 + [0.85] * 20
    assert detect_concept_drift_page_hinkley(shifted, min_samples=20)["drift_detected"] is True


def test_phase8_jwt_issuer_and_production_config_guards() -> None:
    tok = create_access_token("a@b.com", "viewer", 1)
    decoded = decode_access_token(tok)
    assert "jti" in decoded and decoded["iss"] == "SentinelAI"

    bad_prod = Settings(
        ENVIRONMENT="production",
        SECRET_KEY="a" * 40,
        DEMO_MODE=True,
        SEED_DEMO_USERS=False,
    )
    with pytest.raises(RuntimeError, match="DEMO_MODE=true"):
        bad_prod.validate_production_security()

    bad_seed = Settings(
        ENVIRONMENT="production",
        SECRET_KEY="a" * 40,
        DEMO_MODE=False,
        SEED_DEMO_USERS=True,
    )
    with pytest.raises(RuntimeError, match="SEED_DEMO_USERS=true"):
        bad_seed.validate_production_security()

    # Sanity numeric usage to prevent unused import complaints
    assert np.isfinite(out_val := float(decoded["iat"])) and out_val > 0
