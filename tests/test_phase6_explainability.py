"""Tests for Phase 6 SHAP Explainable AI Service, Visualizations & API Schema Alignment."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.schemas.contracts import SHAPExplanationResponse
from ml.config import MLConfig
from ml.explainability.service import SHAPExplanationService
from ml.explainability.shap_explainer import EXPLANATION_LIMITATIONS
from scripts.run_explainability import run_phase6_explainability


def test_shap_explanation_service_single_and_batch_and_schema() -> None:
    cfg = MLConfig()
    if not cfg.bundle_path.exists():
        pytest.skip("Trained model bundle not yet built.")

    service = SHAPExplanationService(config=cfg)
    now = datetime(2026, 11, 18, 14, 0, tzinfo=timezone.utc)
    history = [
        {
            "timestamp": now - timedelta(days=4 - i),
            "amount": 55.0 + i * 3.0,
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.12",
            "tx_status": "completed",
        }
        for i in range(4)
    ]

    normal_tx = {
        "transaction_id": "TX-SHAP-NORM",
        "customer_id": "CUST-SHAP-1",
        "amount": 60.0,
        "timestamp": now,
        "merchant_id": "MRC-GROC-01",
        "payment_method": "credit_card",
        "device_info": "iPhone 15 Pro / iOS 18",
        "location": "New York, US",
        "ip_address": "198.51.10.12",
    }
    suspicious_tx = {
        "transaction_id": "TX-SHAP-FRAUD",
        "customer_id": "CUST-SHAP-1",
        "amount": 4900.0,
        "timestamp": now.replace(hour=2),
        "merchant_id": "MRC-CRP-01",
        "payment_method": "crypto_gateway",
        "device_info": "Headless Chromium / Automated",
        "location": "Lagos, NG",
        "ip_address": "198.19.40.88",
        "failed_attempts_last_24h": 4,
    }

    batch = service.explain_batch(
        [normal_tx, suspicious_tx],
        customer_histories={"CUST-SHAP-1": history},
    )
    assert len(batch) == 2

    norm_res, fraud_res = batch[0], batch[1]
    assert fraud_res["prediction_result"] == "Fraud"
    assert fraud_res["risk_score"] > norm_res["risk_score"]
    assert len(fraud_res["top_contributing_features"]) > 0
    assert len(fraud_res["positive_contributions"]) > 0
    assert len(norm_res["negative_contributions"]) > 0
    assert fraud_res["limitations"] == list(EXPLANATION_LIMITATIONS)

    # Verify API Pydantic schema validates cleanly
    validated = SHAPExplanationResponse(**fraud_res["shap_explanation"])
    assert abs(
        sum(c.shap_value for c in validated.all_contributions) - validated.shap_sum
    ) < 1e-3

    # Verify global importance retrieval
    global_res = service.get_global_importance()
    assert len(global_res["major_fraud_risk_factors"]) > 0


def test_shap_visualizations_and_report_generation(tmp_path: Path) -> None:
    cfg = MLConfig()
    if not cfg.bundle_path.exists():
        pytest.skip("Trained model bundle not yet built.")

    service = SHAPExplanationService(config=cfg)
    bundle = service.engine.load()
    rng = np.random.default_rng(7)
    n = 60
    sample_df = pd.DataFrame(
        {
            col: (
                rng.choice(["credit_card", "crypto_gateway"], size=n)
                if col in cfg.categorical_features
                else rng.uniform(0.0, 10.0, size=n)
            )
            for col in (list(cfg.numeric_features) + list(cfg.categorical_features))
        }
    )
    X_sample = bundle["feature_transformer"].transform(sample_df)
    artifacts = service.generate_explanation_artifacts(
        X_eval=X_sample,
        raw_df_sample=sample_df,
        output_dir=tmp_path / "shap_viz",
        max_summary_samples=40,
    )
    assert len(artifacts["chart_paths"]) == 6
    for cp in artifacts["chart_paths"]:
        assert Path(cp).exists() and Path(cp).stat().st_size > 1000


def test_cli_explainability_report_end_to_end(tmp_path: Path) -> None:
    cfg = MLConfig()
    if not cfg.bundle_path.exists():
        pytest.skip("Trained model bundle not yet built.")

    out = run_phase6_explainability(output_dir=tmp_path / "xai_out", n_synthetic=1500, config=cfg)
    assert Path(out["report_md"]).exists()
    assert len(out["charts"]) == 6
    assert len(out["top_global_features"]) == 5
