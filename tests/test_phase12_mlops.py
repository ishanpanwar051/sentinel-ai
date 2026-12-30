"""Unit and integration tests for Phase 12 MLflow Registry, Drift, Monitoring, Feedback & Rollback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from backend.app.services.monitoring_service import reset_telemetry
from ml.config import MLConfig
from ml.evaluation.drift import build_reference_stats
from ml.mlops.integrity import write_bundle_manifest
from ml.mlops.monitoring import (
    ModelMonitoringEngine,
    check_evidently_availability,
    compute_labeled_performance,
    compute_prediction_distribution,
)
from ml.mlops.registry import MLflowRegistryService


async def _login(client, email: str, password: str) -> str:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


def test_mlflow_registry_service_tracks_compares_syncs_and_stages_bundles(tmp_path: Path) -> None:
    db_uri = f"sqlite:///{(tmp_path / 'test_mlflow.db').as_posix()}"
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    exp_name = "Test-Sentinel-Exp"
    reg_name = "Test_Sentinel_Model"

    mlflow.set_tracking_uri(db_uri)
    mlflow.create_experiment(exp_name, artifact_location=(tmp_path / "mlartifacts").as_uri())
    mlflow.set_experiment(exp_name)

    # Create two dummy valid inference bundles + SHA-256 manifests on disk for v1 & v2 staging/rollback
    for ver, thr in (("v1", 0.50), ("v2", 0.45)):
        vdir = models_dir / "versions" / ver
        vdir.mkdir(parents=True, exist_ok=True)
        bp = vdir / "sentinel_model_bundle.joblib"
        joblib.dump(
            {
                "model_version": ver,
                "calibrated_model": "stub_cal",
                "feature_transformer": "stub_tx",
                "shap_explainer": "stub_shap",
                "feature_names": ["amount"],
                "decision_threshold": thr,
            },
            bp,
        )
        write_bundle_manifest(
            bp,
            model_version=ver,
            model_name="LogisticRegression",
            algorithm="LogisticRegression",
            calibration_method="sigmoid",
        )

    X = np.array([[1.0, 2.0], [2.0, 3.0], [8.0, 9.0], [9.0, 10.0]])
    y = np.array([0, 0, 1, 1])

    with mlflow.start_run(run_name="Candidate_v1") as run1:
        clf1 = LogisticRegression().fit(X, y)
        mlflow.log_param("algorithm", "LogisticRegression")
        mlflow.log_metrics({"test_pr_auc": 0.85, "test_roc_auc": 0.90, "test_recall": 0.82})
        mlflow.sklearn.log_model(clf1, name="model", registered_model_name=reg_name)

    with mlflow.start_run(run_name="Candidate_v2") as run2:
        clf2 = LogisticRegression(alpha=2.0).fit(X, y)
        mlflow.log_param("algorithm", "LogisticRegression_v2")
        mlflow.log_metrics({"test_pr_auc": 0.93, "test_roc_auc": 0.96, "test_recall": 0.90})
        mlflow.sklearn.log_model(clf2, name="model", registered_model_name=reg_name)

    svc = MLflowRegistryService(
        tracking_uri=db_uri,
        experiment_name=exp_name,
        registered_model_name=reg_name,
        models_dir=models_dir,
    )

    runs_info = svc.list_experiment_runs()
    assert len(runs_info["runs"]) == 2
    compared = svc.compare_runs()
    assert compared[0]["run_id"] == run2.info.run_id  # Sorted by PR-AUC descending

    versions = svc.list_registered_versions()
    assert len(versions) == 2

    # Promote v1, then promote v2 -> checks champion & previous_stable aliases
    s1 = svc.sync_version_governance(
        run_id=run1.info.run_id,
        approval_status="approved_active",
        actor_email="admin@sentinelai.dev",
        alias="champion",
    )
    assert s1["synced"] is True
    s2 = svc.sync_version_governance(
        run_id=run2.info.run_id,
        approval_status="approved_active",
        actor_email="admin@sentinelai.dev",
        alias="champion",
        demote_previous_alias="previous_stable",
    )
    assert s2["previous_champion_version"] == s1["mlflow_version"]

    versions_after = {v["version"]: v for v in svc.list_registered_versions()}
    assert "champion" in versions_after[s2["mlflow_version"]]["aliases"]
    assert "previous_stable" in versions_after[s1["mlflow_version"]]["aliases"]

    # Stage v2 then rollback bundle to v1 cleanly
    active_bundle = models_dir / "sentinel_model_bundle.joblib"
    res2 = svc.stage_bundle_version("v2", active_bundle)
    assert res2["swapped"] is True
    assert joblib.load(active_bundle)["model_version"] == "v2"

    res1 = svc.stage_bundle_version("v1", active_bundle)
    assert res1["swapped"] is True
    assert joblib.load(active_bundle)["model_version"] == "v1"
    assert (models_dir / "versions" / ".backup" / "previous_active_bundle.joblib").exists()

    # Validation gate rejects failing candidates & unmatched run_id never tags arbitrary version
    ok, _ = svc.validate_promotion_candidate({"pr_auc": 0.88, "roc_auc": 0.94, "recall": 0.85})
    assert ok is True
    bad_ok, bad_reasons = svc.validate_promotion_candidate({"pr_auc": 0.22, "roc_auc": 0.50, "recall": 0.20})
    assert bad_ok is False
    assert len(bad_reasons) == 3

    unmatched = svc.sync_version_governance(
        run_id="nonexistent-run-id",
        approval_status="approved_active",
        actor_email="admin@sentinelai.dev",
    )
    assert unmatched["synced"] is False

    # Tampered bundle bytes rejected by SHA-256 manifest verification
    tamper_dir = models_dir / "versions" / "v_bad"
    tamper_dir.mkdir(parents=True, exist_ok=True)
    bad_bp = tamper_dir / "sentinel_model_bundle.joblib"
    joblib.dump({"model_version": "v_bad", "calibrated_model": "x", "feature_transformer": "x", "shap_explainer": "x", "feature_names": []}, bad_bp)
    write_bundle_manifest(bad_bp, model_version="v_bad", model_name="Test", algorithm="Test", calibration_method="sigmoid")
    bad_bp.write_bytes(bad_bp.read_bytes() + b"TAMPER")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        svc.stage_bundle_version("v_bad", active_bundle)


def test_monitoring_engine_drift_distribution_and_labeled_recall_fpr() -> None:
    empty_dist = compute_prediction_distribution([])
    assert empty_dist["status"] == "EMPTY"

    preds = [
        {"fraud_probability": 0.05, "risk_score": 8, "risk_category": "Low Risk", "is_fraud_predicted": False, "prediction_confidence": 0.91},
        {"fraud_probability": 0.45, "risk_score": 48, "risk_category": "Medium Risk", "is_fraud_predicted": False, "prediction_confidence": 0.65},
        {"fraud_probability": 0.94, "risk_score": 92, "risk_category": "High Risk", "is_fraud_predicted": True, "prediction_confidence": 0.95},
    ]
    dist = compute_prediction_distribution(preds)
    assert dist["status"] == "AVAILABLE"
    assert dist["total_predictions"] == 3
    assert dist["predicted_fraud_count"] == 1
    assert dist["risk_category_counts"]["High Risk"] == 1
    assert len(dist["probability_histogram"]) == 10

    # Drift evaluation + Evidently compatibility status check
    ev = check_evidently_availability()
    assert "engine" in ev
    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame({"amount": rng.normal(60.0, 15.0, size=200)})
    ref_stats = build_reference_stats(ref_df, ["amount"])
    shifted_df = pd.DataFrame({"amount": rng.normal(4500.0, 200.0, size=40)})

    monitor = ModelMonitoringEngine()
    drift = monitor.evaluate_drift(ref_stats, shifted_df, reference_df=ref_df, min_samples=15)
    assert drift["status"] == "DRIFT_DETECTED"
    assert "amount" in drift["drifted_features"]
    assert "evidently" in drift

    # Labeled metrics: awaiting labels vs labeled degradation alerts
    awaiting = compute_labeled_performance([])
    assert awaiting["status"] == "AWAITING_LABELS"
    assert awaiting["recall"] is None
    assert awaiting["false_positive_rate"] is None

    # 3 FN out of 4 positives -> recall 0.25 (<0.70); 2 FP out of 6 negatives -> FPR 0.333 (>0.05)
    labeled_rows = (
        [{"actual_is_fraud": True, "is_fraud_predicted": False, "fraud_probability": 0.2}] * 3
        + [{"actual_is_fraud": True, "is_fraud_predicted": True, "fraud_probability": 0.9}]
        + [{"actual_is_fraud": False, "is_fraud_predicted": True, "fraud_probability": 0.7}] * 2
        + [{"actual_is_fraud": False, "is_fraud_predicted": False, "fraud_probability": 0.1}] * 4
    )
    perf = compute_labeled_performance(labeled_rows, baseline_metrics={"recall": 0.90})
    assert perf["status"] == "AVAILABLE"
    assert perf["recall"] == pytest.approx(0.25, abs=0.01)
    assert perf["false_positive_rate"] == pytest.approx(2 / 6, abs=0.01)
    assert perf["degradation_detected"] is True

    alerts = monitor.build_health_alerts(
        drift_report=drift,
        latency_telemetry={"inference_latency_ms": {"p95_ms": 320.0}},
        api_error_telemetry={"api_5xx_rate": 0.05},
        labeled_performance=perf,
    )
    categories = {a["category"] for a in alerts}
    assert {"feature_drift", "prediction_latency", "api_errors", "model_performance"}.issubset(categories)


@pytest.mark.asyncio
async def test_phase12_mlops_monitoring_feedback_and_rollback_api_workflow(
    api_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not MLConfig().bundle_path.exists():
        pytest.skip("Trained model bundle not available yet.")

    from backend.app.core.config import get_settings

    reset_telemetry()
    analyst_token = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    admin_token = await _login(api_client, "admin@sentinelai.dev", "SentinelAdmin!2026")
    analyst_headers = {"Authorization": f"Bearer {analyst_token}"}
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    # 1. Query MLflow experiment runs & registered model versions
    runs_resp = await api_client.get("/api/v1/models/mlflow/runs", headers=analyst_headers)
    assert runs_resp.status_code == 200
    assert "runs" in runs_resp.json()
    assert "comparison" in runs_resp.json()

    reg_resp = await api_client.get("/api/v1/models/mlflow/registry", headers=analyst_headers)
    assert reg_resp.status_code == 200
    assert "registered_model_name" in reg_resp.json()

    # 2. Trigger an explicit 404 to verify real API error telemetry increments
    nf_resp = await api_client.get("/api/v1/transactions/NONEXISTENT-P12", headers=analyst_headers)
    assert nf_resp.status_code == 404

    # 3. Initial monitoring check before labels -> explicit AWAITING_LABELS
    mon_before = await api_client.get("/api/v1/models/monitoring", headers=analyst_headers)
    assert mon_before.status_code == 200
    mb = mon_before.json()
    assert mb["labeled_performance"]["status"] == "AWAITING_LABELS"
    assert mb["labeled_performance"]["recall"] is None
    assert mb["api_error_telemetry"]["api_4xx_count"] >= 1

    # 4. Analyze transactions so inference latency + prediction distribution populate
    t0 = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    tx_batch = {
        "transactions": [
            {
                "transaction_id": "TX-P12-NORM-1",
                "customer_id": "CUST-P12-MON",
                "amount": 55.0,
                "timestamp": (t0 - timedelta(days=2)).isoformat(),
                "merchant_id": "MRC-GROC-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro / iOS 18",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            },
            {
                "transaction_id": "TX-P12-NORM-2",
                "customer_id": "CUST-P12-MON",
                "amount": 68.0,
                "timestamp": (t0 - timedelta(days=1)).isoformat(),
                "merchant_id": "MRC-DIN-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro / iOS 18",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            },
            {
                "transaction_id": "TX-P12-ATK-1",
                "customer_id": "CUST-P12-MON",
                "amount": 4800.0,
                "timestamp": (t0 + timedelta(hours=15)).replace(hour=3).isoformat(),
                "merchant_id": "MRC-CRP-01",
                "payment_method": "crypto_gateway",
                "device_info": "Headless Chromium / Automated",
                "location": "Lagos, NG",
                "ip_address": "198.19.40.99",
                "failed_attempts_last_24h": 4,
            },
        ]
    }
    res_batch = await api_client.post("/api/v1/transactions/batch", headers=analyst_headers, json=tx_batch)
    assert res_batch.status_code == 200, res_batch.text

    # 5. Record delayed ground-truth labels
    fb1 = await api_client.post(
        "/api/v1/models/monitoring/feedback",
        headers=analyst_headers,
        json={"transaction_id": "TX-P12-ATK-1", "actual_is_fraud": True, "label_source": "chargeback_confirmed"},
    )
    assert fb1.status_code == 200, fb1.text
    fb2 = await api_client.post(
        "/api/v1/models/monitoring/feedback/batch",
        headers=analyst_headers,
        json={
            "labels": [
                {"transaction_id": "TX-P12-NORM-1", "actual_is_fraud": False, "label_source": "customer_confirmed"},
                {"transaction_id": "TX-P12-NORM-2", "actual_is_fraud": False, "label_source": "customer_confirmed"},
            ]
        },
    )
    assert fb2.status_code == 200

    # 6. Verify monitoring endpoint reports live latency, prediction distribution, labeled recall & FPR
    mon_after = await api_client.get("/api/v1/models/monitoring", headers=analyst_headers)
    assert mon_after.status_code == 200
    ma = mon_after.json()
    assert ma["prediction_distribution"]["total_predictions"] >= 3
    assert ma["latency_telemetry"]["inference_latency_ms"]["count"] >= 3
    assert ma["labeled_performance"]["status"] == "AVAILABLE"
    assert ma["labeled_performance"]["labeled_count"] == 3
    assert ma["labeled_performance"]["recall"] is not None
    assert ma["labeled_performance"]["false_positive_rate"] is not None

    # 7. Approval & Rollback Lifecycle Workflow
    perf = (await api_client.get("/api/v1/models/performance", headers=analyst_headers)).json()
    models_list = perf["models"]
    active_orig = next(m for m in models_list if m["approval_status"] == "approved_active")
    candidate = next(
        m
        for m in models_list
        if m["id"] != active_orig["id"]
        and m.get("model_family") == "supervised"
        and (m.get("test_metrics") or {}).get("pr_auc", 0) >= 0.70
        and (m.get("test_metrics") or {}).get("recall", 0) >= 0.65
    )

    # Isolate promote/rollback MLflow sync calls to temporary DB so workspace mlruns/ stays clean
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'api_mlflow.db').as_posix()}")
    get_settings.cache_clear()
    try:
        # Analyst submits candidate for admin approval
        sub_resp = await api_client.post(
            f"/api/v1/models/{candidate['id']}/submit-approval",
            headers=analyst_headers,
            json={"notes": "Candidate strong PR-AUC in validation."},
        )
        assert sub_resp.status_code == 200
        assert sub_resp.json()["status"] == "pending_approval"

        # Non-admin blocked from rollback
        rb_forbidden = await api_client.post(
            f"/api/v1/models/{active_orig['id']}/rollback",
            headers=analyst_headers,
            json={"confirm_rollback": True, "reason": "Unauthorized rollback check"},
        )
        assert rb_forbidden.status_code == 403

        # Admin promotes candidate cleanly (requires explicit confirm_validation_passed=True)
        promo = await api_client.post(
            f"/api/v1/models/{candidate['id']}/promote",
            headers=admin_headers,
            json={"confirm_validation_passed": True, "notes": "Approved after offline PR-AUC check."},
        )
        assert promo.status_code == 200
        assert promo.json()["status"] == "approved_active"

        # Rollback rejected without confirmation
        rb_unconfirmed = await api_client.post(
            f"/api/v1/models/{active_orig['id']}/rollback",
            headers=admin_headers,
            json={"confirm_rollback": False, "reason": "Testing missing confirmation guard"},
        )
        assert rb_unconfirmed.status_code == 400

        # Admin executes human-approved rollback back to original champion
        rb_ok = await api_client.post(
            f"/api/v1/models/{active_orig['id']}/rollback",
            headers=admin_headers,
            json={"confirm_rollback": True, "reason": "Restoring stable baseline after shadow verification."},
        )
        assert rb_ok.status_code == 200
        assert rb_ok.json()["model_id"] == active_orig["id"]
        assert candidate["id"] in rb_ok.json()["demoted_model_ids"]
    finally:
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        get_settings.cache_clear()

    # Audit log verifies full governance & label trail
    audits = (await api_client.get("/api/v1/analytics/audit-logs", headers=admin_headers)).json()["items"]
    actions = {a["action"] for a in audits}
    assert {
        "GROUND_TRUTH_LABEL_RECORDED",
        "MODEL_SUBMITTED_FOR_APPROVAL",
        "MODEL_PROMOTION_APPROVED",
        "MODEL_ROLLBACK_EXECUTED",
    }.issubset(actions)
