"""Unit and integration tests for Phase 10 Customer Behavioural Analysis Engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ml.config import MLConfig
from ml.features.behavioural import (
    CustomerBehaviouralEngine,
    build_state_from_history,
    compute_behavioural_features_for_tx,
    generate_behavioural_feature_pipeline,
)
from ml.inference.decision_engine import FraudDecisionEngine
from ml.inference.risk_engine import FraudInferenceEngine
from ml.inference.scoring import RiskScorer


def _make_tx(
    *,
    tx_id: str,
    customer_id: str = "CUST-P10",
    amount: float,
    timestamp: datetime,
    merchant_id: str = "MRC-GROC-01",
    payment_method: str = "credit_card",
    device_info: str = "iPhone 15 Pro / iOS 18",
    location: str = "New York, US",
    ip_address: str = "198.51.10.22",
    tx_status: str = "completed",
    failed_attempts_last_24h: int = 0,
) -> dict:
    return {
        "transaction_id": tx_id,
        "customer_id": customer_id,
        "amount": amount,
        "timestamp": timestamp,
        "merchant_id": merchant_id,
        "payment_method": payment_method,
        "device_info": device_info,
        "location": location,
        "ip_address": ip_address,
        "tx_status": tx_status,
        "failed_attempts_last_24h": failed_attempts_last_24h,
    }


def test_behavioural_engine_all_ten_metrics_and_rolling_windows() -> None:
    engine = CustomerBehaviouralEngine()
    now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)

    history = [
        # Older than 30 days (counted in all-time min/max/avg, excluded from 30d rolling stats)
        _make_tx(
            tx_id="H0",
            amount=10.0,
            timestamp=now - timedelta(days=40, hours=1),
            merchant_id="MRC-UTIL-01",
            payment_method="debit_card",
            device_info="MacBook Pro / Safari",
            location="Boston, US",
        ),
        # Inside 30d window (>7d ago)
        _make_tx(
            tx_id="H1",
            amount=60.0,
            timestamp=now - timedelta(days=15, hours=0),
            merchant_id="MRC-GROC-01",
            payment_method="credit_card",
        ),
        # Inside 7d window
        _make_tx(
            tx_id="H2",
            amount=80.0,
            timestamp=now - timedelta(days=3, hours=1),
            merchant_id="MRC-GROC-01",
            payment_method="credit_card",
        ),
        # Inside 24h & 1h window
        _make_tx(
            tx_id="H3",
            amount=150.0,
            timestamp=now - timedelta(minutes=25),
            merchant_id="MRC-DIN-01",
            payment_method="credit_card",
        ),
        # Inside 10m window
        _make_tx(
            tx_id="H4",
            amount=100.0,
            timestamp=now - timedelta(minutes=4),
            merchant_id="MRC-GROC-01",
            payment_method="credit_card",
        ),
    ]

    profile = engine.build_profile(history, customer_id="CUST-P10", reference_ts=now)
    assert profile["behavioural_analysis_available"] is True
    assert profile["history_status"] == "SUFFICIENT_HISTORY"
    assert profile["tx_count"] == 5
    # 1. Average, 2. Max, 3. Min
    assert profile["avg_amount"] == pytest.approx(80.0, abs=0.01)
    assert profile["max_amount"] == pytest.approx(150.0, abs=0.01)
    assert profile["min_amount"] == pytest.approx(10.0, abs=0.01)
    # 4. Transaction frequency (~40.04 days span)
    assert profile["tx_frequency_per_day"] > 0.0
    assert profile["tx_frequency_per_week"] == pytest.approx(profile["tx_frequency_per_day"] * 7.0, abs=0.01)
    # 5. Typical hours
    assert profile["typical_hour_utc"] is not None
    assert 13 in profile["typical_hours_utc"] or 14 in profile["typical_hours_utc"]
    # 6 & 7. Common devices & locations ranked by frequency
    assert profile["common_devices"][0] == "iPhone 15 Pro / iOS 18"
    assert profile["common_locations"][0] == "New York, US"
    # 8. Spending patterns
    patterns = profile["spending_patterns"]
    assert patterns["preferred_payment_methods"]["credit_card"] == 4
    assert patterns["preferred_merchant_categories"]["groceries"] == 3
    assert patterns["weekend_tx_ratio"] is not None
    assert patterns["median_inter_tx_hours"] is not None

    # Evaluate candidate tx at `now` with rolling window checks + 9. velocity + 10. deviation
    candidate = _make_tx(tx_id="CURR-1", amount=240.0, timestamp=now)
    _, report = engine.evaluate_transaction(candidate, customer_history=history)

    rolling = report["rolling_stats"]
    assert rolling["tx_count_last_10m"] == 1
    assert rolling["tx_count_last_1h"] == 2
    assert rolling["tx_count_last_24h"] == 2
    assert rolling["tx_count_last_7d"] == 3
    assert rolling["tx_count_last_30d"] == 4  # Excludes H0 from 40 days ago
    assert rolling["rolling_7d_spend"] == pytest.approx(330.0, abs=0.01)
    assert rolling["rolling_7d_avg_amount"] == pytest.approx(110.0, abs=0.01)
    assert rolling["rolling_7d_min_amount"] == pytest.approx(80.0, abs=0.01)
    assert rolling["rolling_7d_max_amount"] == pytest.approx(150.0, abs=0.01)
    assert rolling["rolling_30d_spend"] == pytest.approx(390.0, abs=0.01)
    assert rolling["rolling_30d_min_amount"] == pytest.approx(60.0, abs=0.01)

    signals = report["current_signals"]
    assert signals["amount_vs_avg_ratio"] == pytest.approx(3.0, abs=0.01)
    assert signals["amount_vs_rolling_7d_avg_ratio"] == pytest.approx(240.0 / 110.0, abs=0.02)
    assert signals["minutes_since_last_tx"] == pytest.approx(4.0, abs=0.01)
    assert signals["historical_spending_deviation_pct"] is not None


def test_all_six_behavioural_risk_indicators_detection() -> None:
    now = datetime(2026, 12, 12, 14, 0, tzinfo=timezone.utc)
    baseline = [
        _make_tx(
            tx_id=f"BASE-{i}",
            amount=50.0 + (i % 3) * 10.0,
            timestamp=now - timedelta(days=28 - i * 4),
            merchant_id="MRC-GROC-01",
            payment_method="credit_card",
            device_info="iPhone 15 Pro / iOS 18",
            location="New York, US",
            ip_address="198.51.10.20",
        )
        for i in range(6)
    ]
    state = build_state_from_history(baseline)

    # Routine transaction matches baseline cleanly -> 0 triggered risk indicators
    routine = _make_tx(tx_id="NORM", amount=58.0, timestamp=now)
    _, norm_report = compute_behavioural_features_for_tx(routine, state)
    assert norm_report["behavioural_risk_score"] == 0
    assert all(not ind["triggered"] for ind in norm_report["risk_indicators"].values())
    assert norm_report["detected_deviations"] == []

    # High-risk multi-vector takeover: unusual amount, night timing, new bot device,
    # new international location, rapid repeat (2 min after BASE-5? Wait: add tx 2m prior),
    # and sudden spending change.
    burst_history = baseline + [
        _make_tx(
            tx_id="BURST-PREV",
            amount=55.0,
            timestamp=now - timedelta(minutes=2),
        )
    ]
    takeover = _make_tx(
        tx_id="TAKEOVER",
        amount=3600.0,
        timestamp=now.replace(hour=3),
        merchant_id="MRC-CRP-01",
        payment_method="crypto_gateway",
        device_info="Headless Chromium / Automated",
        location="Lagos, NG",
        ip_address="198.19.40.99",
    )
    # Place BURST-PREV 2 min before takeover timestamp (at 02:58)
    burst_history[-1]["timestamp"] = takeover["timestamp"] - timedelta(minutes=2)
    burst_state = build_state_from_history(burst_history)

    _, atk_report = compute_behavioural_features_for_tx(takeover, burst_state)
    inds = atk_report["risk_indicators"]
    assert inds["unusual_transaction_amount"]["triggered"] is True
    assert inds["unusual_transaction_timing"]["triggered"] is True
    assert inds["new_device_usage"]["triggered"] is True
    assert inds["unusual_transaction_location"]["triggered"] is True
    assert inds["rapid_repeated_transactions"]["triggered"] is True
    assert inds["sudden_spending_change"]["triggered"] is True
    assert atk_report["behavioural_risk_score"] >= 80


def test_zero_data_leakage_online_and_feature_pipeline() -> None:
    engine = CustomerBehaviouralEngine()
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

    prior_only = [
        _make_tx(tx_id="P1", amount=45.0, timestamp=t0),
        _make_tx(tx_id="P2", amount=55.0, timestamp=t0 + timedelta(days=1)),
    ]
    target_tx = _make_tx(tx_id="P3", amount=60.0, timestamp=t0 + timedelta(days=2))
    with_future = prior_only + [
        _make_tx(
            tx_id="FUTURE-FRAUD",
            amount=99999.0,
            timestamp=t0 + timedelta(days=3),
            device_info="Headless Bot",
            location="Lagos, NG",
        )
    ]

    feats_prior, rep_prior = engine.evaluate_transaction(target_tx, customer_history=prior_only)
    feats_future, rep_future = engine.evaluate_transaction(target_tx, customer_history=with_future)

    assert feats_prior == feats_future
    assert rep_prior["baseline"] == rep_future["baseline"]
    assert rep_prior["rolling_stats"] == rep_future["rolling_stats"]
    assert rep_prior["behavioural_risk_score"] == rep_future["behavioural_risk_score"]

    # Pipeline check on unsorted input DataFrame: earlier rows must remain identical when future added
    df_base = pd.DataFrame(prior_only + [target_tx])
    df_ext = pd.DataFrame(with_future + [target_tx])
    out_base = generate_behavioural_feature_pipeline(df_base)
    out_ext = generate_behavioural_feature_pipeline(df_ext)
    pd.testing.assert_frame_equal(out_base, out_ext.iloc[: len(out_base)])


def test_insufficient_history_explicit_status() -> None:
    engine = CustomerBehaviouralEngine()
    now = datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc)

    empty_profile = engine.build_profile([], customer_id="CUST-ZERO")
    assert empty_profile["behavioural_analysis_available"] is False
    assert empty_profile["history_status"] == "INSUFFICIENT_HISTORY"
    assert empty_profile["insufficient_history"] is True
    assert empty_profile["min_amount"] is None
    assert empty_profile["avg_amount"] is None

    tx = _make_tx(tx_id="T-EMPTY", customer_id="CUST-ZERO", amount=120.0, timestamp=now)
    feats, rep = engine.evaluate_transaction(tx, customer_history=[])
    assert feats["has_customer_history"] == 0
    assert rep["behavioural_analysis_available"] is False
    assert rep["status"] == "UNAVAILABLE_NO_HISTORY"
    assert rep["history_status"] == "INSUFFICIENT_HISTORY"
    assert rep["insufficient_history"] is True
    assert rep["behavioural_risk_score"] == 0
    assert all(
        ind["status"] == "INSUFFICIENT_HISTORY" and ind["triggered"] is False
        for ind in rep["risk_indicators"].values()
    )


def test_behavioural_signals_integrated_with_fraud_engine() -> None:
    scorer = RiskScorer()
    with_beh = scorer.score(
        fraud_probability=0.45,
        anomaly_score=0.50,
        has_customer_history=True,
        behavioural_risk_score=95,
    )
    without_beh = scorer.score(
        fraud_probability=0.45,
        anomaly_score=0.50,
        has_customer_history=True,
        behavioural_risk_score=0,
    )
    assert with_beh["risk_score"] > without_beh["risk_score"]
    assert with_beh["score_components"]["behavioural_contribution"] > 0.0
    assert with_beh["risk_score_is_calibrated_probability"] is False

    decider = FraudDecisionEngine()
    decision = decider.decide(
        fraud_probability=0.45,
        risk_score=with_beh["risk_score"],
        risk_category=with_beh["risk_category"],
        anomaly_score=0.50,
        behavioural_deviations=["New device usage"],
        behavioural_risk_score=95,
        behavioural_risk_indicators={
            "new_device_usage": {"triggered": True},
            "unusual_transaction_amount": {"triggered": True},
        },
    )
    assert decision["behavioural_risk_score"] == 95
    assert "new_device_usage" in decision["triggered_behavioural_indicators"]
    assert any("behavioural" in p.lower() for p in decision["triggered_policies"])

    cfg = MLConfig()
    if cfg.bundle_path.exists():
        ml_engine = FraudInferenceEngine(cfg.bundle_path, cfg)
        t0 = datetime(2026, 12, 10, 13, 0, tzinfo=timezone.utc)
        hist = [
            _make_tx(tx_id=f"MLH-{i}", amount=50.0, timestamp=t0 - timedelta(days=5 - i))
            for i in range(4)
        ]
        # Pass a future anomaly inside `customer_history` to verify inference engine strips it
        future_trap = hist + [
            _make_tx(
                tx_id="FUTURE-TRAP",
                amount=80000.0,
                timestamp=t0 + timedelta(hours=2),
                device_info="Headless Bot",
                location="Lagos, NG",
            )
        ]
        clean_res = ml_engine.predict_transaction(
            _make_tx(tx_id="ML-CURR", amount=52.0, timestamp=t0),
            customer_history=future_trap,
        )
        assert clean_res["behavioural_risk_score"] == 0
        assert clean_res["behavioural_analysis"]["baseline"]["max_amount"] == pytest.approx(50.0, abs=0.01)


@pytest.mark.asyncio
async def test_phase10_customer_behaviour_api_endpoints(api_client) -> None:
    if not MLConfig().bundle_path.exists():
        pytest.skip("Trained model bundle not available yet.")

    login_resp = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "analyst@sentinelai.dev", "password": "SentinelAnalyst!2026"},
    )
    assert login_resp.status_code == 200
    headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

    # 1. Explicit insufficient-history status for unknown customer (profile + evaluate)
    miss_prof = await api_client.get("/api/v1/customers/CUST-P10-NONE/behavior", headers=headers)
    assert miss_prof.status_code == 200
    mp_data = miss_prof.json()
    assert mp_data["behavioural_analysis_available"] is False
    assert mp_data["history_status"] == "INSUFFICIENT_HISTORY"
    assert mp_data["insufficient_history"] is True
    assert mp_data["min_amount"] is None

    t0 = datetime(2026, 12, 1, 13, 0, tzinfo=timezone.utc)
    miss_eval = await api_client.post(
        "/api/v1/customers/CUST-P10-NONE/behavior/evaluate",
        headers=headers,
        json={
            "amount": 125.0,
            "timestamp": t0.isoformat(),
            "merchant_id": "MRC-GROC-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.22",
        },
    )
    assert miss_eval.status_code == 200
    me_data = miss_eval.json()
    assert me_data["behavioural_analysis_available"] is False
    assert me_data["history_status"] == "INSUFFICIENT_HISTORY"
    assert me_data["insufficient_history"] is True
    assert me_data["risk_indicators"]["unusual_transaction_amount"]["status"] == "INSUFFICIENT_HISTORY"

    # 2. Ingest chronological baseline transactions for CUST-P10-API
    batch_payload = {
        "transactions": [
            {
                "transaction_id": "TX-P10-API-1",
                "customer_id": "CUST-P10-API",
                "amount": 25.0,
                "timestamp": (t0 - timedelta(days=10)).isoformat(),
                "merchant_id": "MRC-GROC-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro / iOS 18",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            },
            {
                "transaction_id": "TX-P10-API-2",
                "customer_id": "CUST-P10-API",
                "amount": 55.0,
                "timestamp": (t0 - timedelta(days=5)).isoformat(),
                "merchant_id": "MRC-DIN-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro / iOS 18",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            },
            {
                "transaction_id": "TX-P10-API-3",
                "customer_id": "CUST-P10-API",
                "amount": 95.0,
                "timestamp": (t0 - timedelta(days=1)).isoformat(),
                "merchant_id": "MRC-RET-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro / iOS 18",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            },
            {
                "transaction_id": "TX-P10-API-4",
                "customer_id": "CUST-P10-API",
                "amount": 65.0,
                "timestamp": (t0 - timedelta(minutes=2)).isoformat(),
                "merchant_id": "MRC-GROC-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro / iOS 18",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            },
        ]
    }
    ing = await api_client.post("/api/v1/transactions/batch", headers=headers, json=batch_payload)
    assert ing.status_code == 200, ing.text

    # 3. Verify GET /behavior exposes Phase 10 metrics, rolling stats & spending patterns
    prof = await api_client.get("/api/v1/customers/CUST-P10-API/behavior", headers=headers)
    assert prof.status_code == 200
    pdata = prof.json()
    assert pdata["behavioural_analysis_available"] is True
    assert pdata["history_status"] == "SUFFICIENT_HISTORY"
    assert pdata["tx_count"] == 4
    assert pdata["min_amount"] == pytest.approx(25.0, abs=0.01)
    assert pdata["max_amount"] == pytest.approx(95.0, abs=0.01)
    assert pdata["avg_amount"] == pytest.approx(60.0, abs=0.01)
    assert pdata["tx_frequency_per_day"] > 0.0
    assert len(pdata["typical_hours_utc"]) >= 1
    assert pdata["rolling_stats"]["tx_count_last_7d"] >= 3
    assert pdata["spending_patterns"]["preferred_payment_methods"]["credit_card"] == 4

    # 4. Verify causal `as_of` cutoff leaks zero later transactions
    as_of_cutoff = (t0 - timedelta(days=3)).isoformat()
    causal_prof = await api_client.get(
        "/api/v1/customers/CUST-P10-API/behavior",
        headers=headers,
        params={"as_of": as_of_cutoff},
    )
    assert causal_prof.status_code == 200
    cdata = causal_prof.json()
    assert cdata["tx_count"] == 2
    assert cdata["max_amount"] == pytest.approx(55.0, abs=0.01)

    # 5. Evaluate anomalous candidate without persisting it
    eval_ts = (t0 + timedelta(hours=14)).replace(hour=3)  # 03:00 next day vs 13:00 UTC baseline
    # Place TX-P10-API-4 isn't 2m before 03:00; test burst at `t0` first for rapid repeat!
    burst_eval = await api_client.post(
        "/api/v1/customers/CUST-P10-API/behavior/evaluate",
        headers=headers,
        json={
            "amount": 2900.0,
            "timestamp": t0.isoformat(),
            "merchant_id": "MRC-CRP-01",
            "payment_method": "crypto_gateway",
            "device_info": "Headless Chromium / Automated",
            "location": "Lagos, NG",
            "ip_address": "198.19.40.99",
        },
    )
    assert burst_eval.status_code == 200
    bdata = burst_eval.json()
    assert bdata["behavioural_analysis_available"] is True
    assert bdata["risk_indicators"]["unusual_transaction_amount"]["triggered"] is True
    assert bdata["risk_indicators"]["new_device_usage"]["triggered"] is True
    assert bdata["risk_indicators"]["unusual_transaction_location"]["triggered"] is True
    assert bdata["risk_indicators"]["rapid_repeated_transactions"]["triggered"] is True
    assert bdata["risk_indicators"]["sudden_spending_change"]["triggered"] is True
    assert bdata["behavioural_risk_score"] >= 70

    # Also test off-hours timing evaluation via API
    night_eval = await api_client.post(
        "/api/v1/customers/CUST-P10-API/behavior/evaluate",
        headers=headers,
        json={
            "amount": 70.0,
            "timestamp": eval_ts.isoformat(),
            "merchant_id": "MRC-GROC-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.22",
        },
    )
    assert night_eval.status_code == 200
    assert night_eval.json()["risk_indicators"]["unusual_transaction_timing"]["triggered"] is True

    # Confirm non-mutating evaluations did NOT alter persisted tx_count
    prof_after = await api_client.get("/api/v1/customers/CUST-P10-API/behavior", headers=headers)
    assert prof_after.status_code == 200
    assert prof_after.json()["tx_count"] == 4
