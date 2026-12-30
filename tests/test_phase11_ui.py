"""UI, visualization, theme, API-client, empty/error-state, and Streamlit AppTest suite (Phase 11)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.api_client import SentinelAPIClient, SentinelAPIError
from dashboard.components.charts import (
    build_confusion_matrix_chart,
    build_customer_spending_trajectory,
    build_drift_psi_chart,
    build_fraud_trends_chart,
    build_global_shap_chart,
    build_hourly_activity_patterns_chart,
    build_latency_percentiles_chart,
    build_live_risk_timeline,
    build_merchant_category_patterns_chart,
    build_mlflow_comparison_chart,
    build_payment_method_chart,
    build_pr_curves_chart,
    build_precision_recall_comparison_chart,
    build_prediction_distribution_chart,
    build_risk_distribution_chart,
    build_risk_gauge,
    build_risk_score_histogram,
    build_roc_curves_chart,
    build_shap_direction_chart,
    build_shap_local_chart,
    build_transaction_volume_chart,
)
from dashboard.styles import get_theme_palette

APP_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"


def _sample_tx_analysis(tx_id: str = "TX-UI-1", risk_score: int = 82) -> dict[str, Any]:
    now = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc).isoformat()
    cat = "Low Risk" if risk_score <= 29 else ("Medium Risk" if risk_score <= 69 else "High Risk")
    return {
        "transaction_id": tx_id,
        "customer_id": "CUST-1000",
        "amount": 2850.0 if risk_score >= 70 else 65.0,
        "timestamp": now,
        "merchant_id": "MRC-CRP-01",
        "merchant_category": "crypto_exchange" if risk_score >= 70 else "groceries",
        "payment_method": "crypto_gateway" if risk_score >= 70 else "credit_card",
        "device_info": "Headless Chromium / Automated",
        "location": "Lagos, NG",
        "ip_address": "198.19.40.88",
        "status": "completed",
        "is_synthetic_demo": True,
        "fraud_probability": 0.91 if risk_score >= 70 else 0.04,
        "is_probability_calibrated": True,
        "calibration_method": "sigmoid",
        "anomaly_score": 0.85 if risk_score >= 70 else 0.12,
        "risk_score": risk_score,
        "risk_category": cat,
        "risk_score_is_calibrated_probability": False,
        "risk_score_note": "Composite risk index (0-100); not a calibrated probability.",
        "prediction_result": "Fraud" if risk_score >= 70 else "Genuine",
        "is_fraud_predicted": risk_score >= 70,
        "decision_threshold": 0.5,
        "prediction_confidence": 0.92,
        "confidence_band": "High Confidence",
        "recommended_action": "RECOMMEND_SIMULATED_BLOCK" if risk_score >= 70 else "APPROVE",
        "model_name": "xgboost",
        "model_version": "v_test",
        "risk_factors": ["Unusual transaction amount", "New device usage"],
        "explanation_summary": "Flagged primarily due to amount spike and unfamiliar headless device.",
        "shap_explanation": {
            "base_value": -2.1,
            "shap_sum": 1.6,
            "attribution_space": "base_estimator_log_odds",
            "top_risk_factors": [
                {
                    "feature": "amount_vs_customer_avg_ratio",
                    "label": "Amount vs Customer Avg",
                    "value": 35.0,
                    "shap_value": 1.45,
                    "abs_shap": 1.45,
                    "direction": "risk_increasing",
                }
            ],
            "positive_contributions": [
                {
                    "feature": "amount_vs_customer_avg_ratio",
                    "label": "Amount vs Customer Avg",
                    "value": 35.0,
                    "shap_value": 1.45,
                    "abs_shap": 1.45,
                    "direction": "risk_increasing",
                }
            ],
            "negative_contributions": [
                {
                    "feature": "prior_tx_count",
                    "label": "Prior Customer Transactions",
                    "value": 10,
                    "shap_value": -0.25,
                    "abs_shap": 0.25,
                    "direction": "risk_decreasing",
                }
            ],
            "all_contributions": [
                {
                    "feature": "amount_vs_customer_avg_ratio",
                    "label": "Amount vs Customer Avg",
                    "value": 35.0,
                    "shap_value": 1.45,
                    "abs_shap": 1.45,
                    "direction": "risk_increasing",
                },
                {
                    "feature": "prior_tx_count",
                    "label": "Prior Customer Transactions",
                    "value": 10,
                    "shap_value": -0.25,
                    "abs_shap": 0.25,
                    "direction": "risk_decreasing",
                },
            ],
            "risk_reason_labels": ["Unusual transaction amount"],
            "explanation_summary": "Flagged primarily due to amount spike.",
        },
        "behavioural_analysis": {
            "behavioural_analysis_available": True,
            "status": "AVAILABLE",
            "history_status": "SUFFICIENT_HISTORY",
            "insufficient_history": False,
            "baseline_reliable": True,
            "message": "Compared against 10 prior historical transactions.",
            "behavioural_risk_score": 78,
            "baseline": {"prior_tx_count": 10, "avg_amount": 80.0, "min_amount": 20.0, "max_amount": 150.0},
            "rolling_stats": {"tx_count_last_7d": 3, "rolling_7d_spend": 240.0},
            "spending_patterns": {"weekend_tx_ratio": 0.2, "night_tx_ratio": 0.0},
            "current_signals": {"amount_vs_avg_ratio": 35.6},
            "risk_indicators": {
                "unusual_transaction_amount": {
                    "status": "AVAILABLE",
                    "triggered": True,
                    "severity": "high",
                    "score_contribution": 25,
                    "reason": "Amount 35.6x customer baseline.",
                }
            },
            "detected_deviations": ["Unusual transaction amount ($2,850.00 vs $80.00 avg)"],
        },
        "alert_created": risk_score >= 30,
        "alert_id": 1 if risk_score >= 30 else None,
        "analyzed_at": now,
    }


def _populated_api_handler(method: str, path: str, **kwargs: Any) -> Any:
    now = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
    if path == "/api/v1/auth/login":
        return {
            "access_token": "tok-ui-test",
            "token_type": "bearer",
            "expires_in_minutes": 60,
            "user": {
                "id": 1,
                "email": "admin@sentinelai.dev",
                "full_name": "Sentinel Admin",
                "role": "admin",
                "is_active": True,
                "created_at": now.isoformat(),
            },
        }
    if path == "/api/v1/analytics/overview":
        return {
            "total_transactions": 12,
            "fraudulent_transactions": 3,
            "genuine_transactions": 9,
            "fraud_amount": 8500.0,
            "genuine_amount": 920.0,
            "fraud_detection_rate": 0.25,
            "average_risk_score": 32.5,
            "open_alerts_count": 2,
            "simulated_blocked_count": 1,
            "risk_distribution": {"Low Risk": 8, "Medium Risk": 1, "High Risk": 3},
            "fraud_trends": [
                {
                    "date": "2026-12-14",
                    "total_transactions": 5,
                    "flagged_transactions": 1,
                    "total_amount": 1800.0,
                    "avg_risk_score": 25.0,
                    "avg_fraud_probability": 0.18,
                },
                {
                    "date": "2026-12-15",
                    "total_transactions": 7,
                    "flagged_transactions": 2,
                    "total_amount": 7620.0,
                    "avg_risk_score": 37.8,
                    "avg_fraud_probability": 0.31,
                },
            ],
            "payment_method_breakdown": [
                {"payment_method": "credit_card", "total_count": 9, "flagged_count": 0, "flagged_rate": 0.0, "total_amount": 920.0},
                {"payment_method": "crypto_gateway", "total_count": 3, "flagged_count": 3, "flagged_rate": 1.0, "total_amount": 8500.0},
            ],
            "data_is_empty": False,
        }
    if path == "/api/v1/transactions":
        items = [
            {
                "transaction_id": f"TX-UI-{i}",
                "customer_id": "CUST-1000",
                "amount": 2850.0 if i == 1 else 62.0,
                "timestamp": (now - timedelta(hours=i * 3)).isoformat(),
                "merchant_id": "MRC-CRP-01" if i == 1 else "MRC-GROC-01",
                "merchant_category": "crypto_exchange" if i == 1 else "groceries",
                "payment_method": "crypto_gateway" if i == 1 else "credit_card",
                "device_info": "Headless Chromium" if i == 1 else "iPhone 15 Pro",
                "location": "Lagos, NG" if i == 1 else "New York, US",
                "ip_address": "198.19.40.88" if i == 1 else "198.51.10.22",
                "status": "completed",
                "is_synthetic_demo": True,
                "fraud_probability": 0.91 if i == 1 else 0.04,
                "risk_score": 82 if i == 1 else 12,
                "risk_category": "High Risk" if i == 1 else "Low Risk",
                "is_fraud_predicted": i == 1,
                "prediction_confidence": 0.92,
                "explanation_summary": "Verified SHAP attribution.",
            }
            for i in range(1, 5)
        ]
        return {"total": len(items), "limit": 50, "offset": 0, "items": items}
    if path.startswith("/api/v1/transactions/TX-"):
        tx_id = path.split("/")[-1]
        return _sample_tx_analysis(tx_id=tx_id, risk_score=82)
    if path == "/api/v1/transactions/analyze":
        return _sample_tx_analysis(tx_id="TX-UI-NEW", risk_score=82)
    if path == "/api/v1/transactions/batch":
        return {"total_processed": 1, "flagged_count": 0, "results": [_sample_tx_analysis(tx_id="TX-B-1", risk_score=14)]}
    if path == "/api/v1/fraud/alerts":
        return {
            "total": 1,
            "items": [
                {
                    "id": 1,
                    "transaction_id": "TX-UI-1",
                    "customer_id": "CUST-1000",
                    "amount": 2850.0,
                    "merchant_id": "MRC-CRP-01",
                    "location": "Lagos, NG",
                    "risk_score": 82,
                    "risk_category": "High Risk",
                    "fraud_probability": 0.91,
                    "status": "open",
                    "requires_human_approval": True,
                    "risk_factors": ["Unusual transaction amount", "New device usage"],
                    "explanation_summary": "Flagged by XGBoost & behavioural profiling.",
                    "created_at": now.isoformat(),
                }
            ],
        }
    if path == "/api/v1/customers":
        return {
            "total": 1,
            "items": [{"customer_id": "CUST-1000", "tx_count": 10, "avg_amount": 80.0, "max_amount": 150.0}],
        }
    if path == "/api/v1/customers/CUST-1000/behavior":
        return {
            "customer_id": "CUST-1000",
            "behavioural_analysis_available": True,
            "history_status": "SUFFICIENT_HISTORY",
            "insufficient_history": False,
            "baseline_reliable": True,
            "message": "Baseline computed across 4 historical transactions.",
            "tx_count": 4,
            "avg_amount": 72.5,
            "max_amount": 150.0,
            "min_amount": 25.0,
            "std_amount": 41.2,
            "tx_frequency_per_day": 0.8,
            "tx_frequency_per_week": 5.6,
            "typical_hour_utc": 14.0,
            "typical_hours_utc": [14, 15],
            "common_devices": ["iPhone 15 Pro"],
            "common_locations": ["New York, US"],
            "common_ip_prefixes": ["198.51"],
            "rolling_stats": {"tx_count_last_7d": 3, "tx_count_last_30d": 4, "rolling_7d_spend": 210.0},
            "spending_patterns": {"weekend_tx_ratio": 0.25, "night_tx_ratio": 0.0},
            "last_transaction_at": now.isoformat(),
            "recent_transactions": _populated_api_handler("GET", "/api/v1/transactions")["items"],
        }
    if path == "/api/v1/models/performance":
        curves = {"pr": {"recall": [0.0, 0.8, 1.0], "precision": [1.0, 0.9, 0.2]}, "roc": {"fpr": [0.0, 0.05, 1.0], "tpr": [0.0, 0.9, 1.0]}}
        return {
            "active_model": {"id": 1, "model_name": "xgboost"},
            "models": [
                {
                    "id": 1,
                    "model_name": "xgboost",
                    "model_version": "v_test",
                    "model_family": "supervised",
                    "imbalance_strategy": "scale_pos_weight",
                    "is_calibrated": True,
                    "approval_status": "approved_active",
                    "test_metrics": {
                        "pr_auc": 0.93,
                        "roc_auc": 0.97,
                        "f1_score": 0.89,
                        "precision": 0.91,
                        "recall": 0.87,
                        "false_positive_rate": 0.01,
                        "brier_score": 0.02,
                        "ece": 0.01,
                        "confusion_matrix": {"tn": 980, "fp": 10, "fn": 5, "tp": 45},
                        "curves": curves,
                    },
                }
            ],
            "smote_cv_benchmark": {"mean_pr_auc": 0.88},
            "dataset_metadata": {"dataset_name": "synthetic_demo", "is_synthetic": True, "split_sizes": {"train": 600, "test": 200}},
            "global_shap_importance": [],
            "eda_summary": {"total_rows": 1000, "fraud_count": 50, "fraud_rate": 0.05, "imbalance_ratio": 19},
        }
    if path == "/api/v1/models/explainability/global":
        return {
            "features": [
                {"feature": "amount", "label": "Transaction amount", "mean_abs_shap": 0.82, "mean_signed_shap": 0.41},
                {"feature": "prior_tx_count", "label": "Prior transaction count", "mean_abs_shap": 0.35, "mean_signed_shap": -0.18},
            ],
            "available": True,
            "limitations": ["SHAP explains the base estimator prior to probability calibration."],
        }
    if path == "/api/v1/health":
        return {
            "status": "healthy",
            "app_name": "SentinelAI",
            "version": "1.0.0",
            "environment": "test",
            "demo_mode": True,
            "database": {"connected": True, "dialect": "postgresql"},
            "redis": {"connected": True, "mode": "redis"},
            "ml_engine": {"loaded": True, "model_name": "xgboost", "model_version": "v_test"},
            "mlflow": {"store_ready": True},
            "timestamp": now.isoformat(),
        }
    if path == "/api/v1/models/drift":
        return {
            "status": "OK",
            "message": "No critical drift observed.",
            "features": [{"feature": "amount", "psi": 0.04, "status": "OK", "ks_p_value": 0.65}],
            "evidently": {"available": False, "engine": "scipy_psi_ks_fallback", "reason": "Test mode"},
        }
    if path == "/api/v1/models/monitoring":
        return {
            "generated_at": now.isoformat(),
            "active_model": {"loaded": True, "model_name": "xgboost", "model_version": "v_test"},
            "prediction_distribution": {
                "status": "AVAILABLE",
                "total_predictions": 4,
                "predicted_fraud_count": 1,
                "predicted_fraud_rate": 0.25,
                "risk_category_counts": {"Low Risk": 3, "Medium Risk": 0, "High Risk": 1},
                "probability_histogram": [
                    {"bin_label": "0.0–0.1", "count": 3, "share": 0.75},
                    {"bin_label": "0.9–1.0", "count": 1, "share": 0.25},
                ],
            },
            "data_and_feature_drift": {
                "status": "OK",
                "message": "No critical drift observed.",
                "features": [{"feature": "amount", "psi": 0.04, "status": "OK", "ks_p_value": 0.65}],
                "evidently": {"available": False, "engine": "scipy_psi_ks_fallback", "reason": "Test mode"},
            },
            "latency_telemetry": {
                "api_latency_ms": {"count": 10, "avg_ms": 12.0, "p50_ms": 10.0, "p95_ms": 22.0, "p99_ms": 25.0, "max_ms": 26.0},
                "inference_latency_ms": {"count": 4, "avg_ms": 8.0, "p50_ms": 7.5, "p95_ms": 14.0, "p99_ms": 15.0, "max_ms": 15.0},
            },
            "api_error_telemetry": {
                "api_requests_total": 10,
                "api_4xx_count": 0,
                "api_5xx_count": 0,
                "api_error_count": 0,
                "api_error_rate": 0.0,
                "api_5xx_rate": 0.0,
                "status_code_counts": {"200": 10},
                "recent_api_errors": [],
            },
            "labeled_performance": {
                "status": "AVAILABLE",
                "labeled_count": 4,
                "recall": 1.0,
                "false_positive_rate": 0.0,
                "precision": 1.0,
                "confusion_matrix": {"tn": 3, "fp": 0, "fn": 0, "tp": 1},
                "message": "Computed across 4 labeled transactions.",
            },
            "alert_review_outcomes": {"total_alerts": 1, "open_alerts": 1},
            "health_alerts": [],
        }
    if path == "/api/v1/models/mlflow/runs":
        return {
            "experiment_id": "1",
            "experiment_name": "SentinelAI-Fraud-Detection",
            "runs": [
                {
                    "run_id": "run1234567890",
                    "run_name": "SentinelAI_Champion_XGBoost",
                    "status": "FINISHED",
                    "duration_seconds": 2.4,
                    "metrics": {"calibrated_test_pr_auc": 0.93, "calibrated_test_roc_auc": 0.97, "calibrated_test_f1": 0.89},
                    "params": {},
                    "tags": {},
                    "start_time": now.isoformat(),
                }
            ],
        }
    if path == "/api/v1/models/mlflow/registry":
        return {
            "registered_model_name": "SentinelAI_Fraud_Detector",
            "total_versions": 1,
            "versions": [
                {
                    "version": "1",
                    "aliases": ["champion"],
                    "run_id": "run1234567890",
                    "tags": {"approval_status": "approved_active"},
                    "status": "READY",
                    "created_at": now.isoformat(),
                }
            ],
        }
    if path == "/api/v1/models/integrity":
        return {
            "model_name": "xgboost",
            "model_version": "v_test",
            "shadow_model_name": "LightGBM",
            "calibration_method": "sigmoid_platt",
            "integrity": {"status": "VERIFIED", "actual_sha256": "abc123def4567890" * 4},
        }
    if path.startswith("/api/v1/graph/entity/"):
        cid = path.split("/")[-1]
        return {
            "customer_id": cid,
            "graph_risk_score": 28,
            "connected_component_size": 3,
            "shared_device_customers": ["CUST-2001"],
            "shared_ip_customers": [],
            "indicators": ["Shares device fingerprint with 1 other simulated account (advisory)."],
            "ego_subgraph": {
                "nodes": [
                    {"id": f"cust:{cid}", "entity_type": "customer", "label": cid, "x": 0.0, "y": 0.0, "is_target": True, "tx_count": 4, "flagged_tx_count": 1},
                    {"id": "dev:Headless", "entity_type": "device", "label": "Headless", "x": 0.8, "y": 0.2, "is_target": False, "tx_count": 2, "flagged_tx_count": 1},
                ],
                "edges": [{"source": f"cust:{cid}", "target": "dev:Headless"}],
            },
        }
    if path.startswith("/api/v1/assistant/investigate/"):
        tx_id = path.split("/")[-1]
        return {
            "transaction_id": tx_id,
            "summary_markdown": "### Observed Facts\n- Simulated high-risk alert.\n### Recommended Next Step\n- Escalate for human review.",
            "matched_policies": [],
            "auto_block_executed": False,
        }
    if path == "/api/v1/analytics/audit-logs":
        return {
            "items": [
                {
                    "id": 1,
                    "actor_email": "admin@sentinelai.dev",
                    "action": "ANALYZE_TRANSACTION",
                    "resource_type": "transaction",
                    "resource_id": "TX-UI-1",
                    "created_at": now.isoformat(),
                }
            ]
        }
    raise AssertionError(f"Unhandled mock endpoint: {method} {path}")


def test_theme_palettes_and_all_plotly_charts() -> None:
    ov = _populated_api_handler("GET", "/api/v1/analytics/overview")
    txs = _populated_api_handler("GET", "/api/v1/transactions")["items"]
    perf = _populated_api_handler("GET", "/api/v1/models/performance")
    shap_g = _populated_api_handler("GET", "/api/v1/models/explainability/global")["features"]
    drift = _populated_api_handler("GET", "/api/v1/models/drift")["features"]
    tx_detail = _sample_tx_analysis()

    mon = _populated_api_handler("GET", "/api/v1/models/monitoring")
    ml_runs = _populated_api_handler("GET", "/api/v1/models/mlflow/runs")["runs"]

    for theme in ("Dark", "Light"):
        pal = get_theme_palette(theme)
        figs = [
            build_risk_gauge(82, pal),
            build_fraud_trends_chart(ov["fraud_trends"], pal),
            build_transaction_volume_chart(ov["fraud_trends"], pal),
            build_risk_distribution_chart(ov["risk_distribution"], pal),
            build_risk_score_histogram(txs, pal),
            build_payment_method_chart(ov["payment_method_breakdown"], pal),
            build_hourly_activity_patterns_chart(txs, pal),
            build_merchant_category_patterns_chart(txs, pal),
            build_live_risk_timeline(txs, pal),
            build_confusion_matrix_chart({"tn": 90, "fp": 2, "fn": 3, "tp": 15}, pal, "CM"),
            build_precision_recall_comparison_chart(perf["models"], pal),
            build_pr_curves_chart(perf["models"], pal),
            build_roc_curves_chart(perf["models"], pal),
            build_global_shap_chart(shap_g, pal),
            build_shap_direction_chart(shap_g, pal),
            build_shap_local_chart(tx_detail["shap_explanation"]["all_contributions"], pal),
            build_customer_spending_trajectory(txs, 72.5, pal, "Trajectory"),
            build_drift_psi_chart(drift, pal),
            build_prediction_distribution_chart(mon["prediction_distribution"]["probability_histogram"], pal),
            build_latency_percentiles_chart(mon["latency_telemetry"], pal),
            build_mlflow_comparison_chart(ml_runs, pal),
        ]
        for fig in figs:
            assert isinstance(fig, go.Figure)
            assert len(fig.data) >= 1
            assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"


def test_api_client_error_handling_and_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_requests: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((request.method, str(request.url), dict(request.headers)))
        if request.url.path == "/api/v1/fail":
            return httpx.Response(503, json={"message": "database unavailable"})
        return httpx.Response(200, json={"total": 0, "items": []})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    client = SentinelAPIClient(base_url="http://mockserver", token="abc-jwt")

    res = client.list_transactions(limit=25, offset=25, risk_category="High Risk", is_fraud_predicted=True)
    assert res["total"] == 0
    assert "offset=25" in captured_requests[0][1]
    assert "risk_category=High+Risk" in captured_requests[0][1]
    assert captured_requests[0][2]["authorization"] == "Bearer abc-jwt"

    client.get_customer_behavior("CUST-1", as_of="2026-12-01T00:00:00Z")
    assert "as_of=" in captured_requests[1][1]

    with pytest.raises(SentinelAPIError, match="API 503: database unavailable") as exc_info:
        client._request("GET", "/api/v1/fail")
    assert exc_info.value.status_code == 503


def test_streamlit_apptest_auth_theme_toggle_and_all_six_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mock_request(self: SentinelAPIClient, method: str, path: str, **kwargs: Any) -> Any:
        return _populated_api_handler(method, path, **kwargs)

    monkeypatch.setattr(SentinelAPIClient, "_request", mock_request)

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.info) >= 1  # Sign-in prompt before authentication

    # Sign in via sidebar form
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.session_state["auth_token"] == "tok-ui-test"

    # Toggle Dark -> Light theme cleanly
    theme_radio = next(r for r in at.sidebar.radio if r.label == "Theme")
    theme_radio.set_value("Light").run()
    assert not at.exception
    assert at.session_state["theme"] == "Light"

    # Navigate across all 6 consolidated primary sections
    sections = [
        "Overview",
        "Transaction Analysis",
        "Fraud Alerts",
        "Transactions",
        "Customers",
        "System & Models",
    ]
    for sec_name in sections:
        nav_radio = next(r for r in at.sidebar.radio if r.label == "Navigation")
        nav_radio.set_value(sec_name).run()
        assert not at.exception, f"Exception on section {sec_name}: {at.exception}"

    # Verify interactive transaction analysis submission (Basic + Advanced Options)
    nav_radio = next(r for r in at.sidebar.radio if r.label == "Navigation")
    nav_radio.set_value("Transaction Analysis").run()
    submit_btn = next(b for b in at.button if "Analyze Transaction" in b.label)
    submit_btn.click().run()
    assert not at.exception
    assert at.session_state["last_analysis_result"]["risk_score"] == 82

    # Verify viewer RBAC restricts transaction scoring and alert/model mutation controls
    at.session_state["auth_user"] = {
        **at.session_state["auth_user"],
        "role": "viewer",
    }
    nav_radio = next(r for r in at.sidebar.radio if r.label == "Navigation")
    nav_radio.set_value("Transaction Analysis").run()
    assert not at.exception
    assert not any("Analyze Transaction" in b.label for b in at.button)

    nav_radio = next(r for r in at.sidebar.radio if r.label == "Navigation")
    nav_radio.set_value("System & Models").run()
    assert not at.exception
    assert any("Admin role required" in info.value for info in at.info)


def test_streamlit_apptest_empty_and_error_states(monkeypatch: pytest.MonkeyPatch) -> None:
    def empty_request(self: SentinelAPIClient, method: str, path: str, **kwargs: Any) -> Any:
        if path == "/api/v1/auth/login":
            return _populated_api_handler(method, path)
        if path == "/api/v1/analytics/overview":
            return {
                "total_transactions": 0,
                "fraudulent_transactions": 0,
                "genuine_transactions": 0,
                "fraud_amount": 0.0,
                "genuine_amount": 0.0,
                "fraud_detection_rate": 0.0,
                "average_risk_score": 0.0,
                "open_alerts_count": 0,
                "simulated_blocked_count": 0,
                "risk_distribution": {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0},
                "fraud_trends": [],
                "payment_method_breakdown": [],
                "data_is_empty": True,
            }
        if path in ("/api/v1/transactions", "/api/v1/fraud/alerts", "/api/v1/customers", "/api/v1/analytics/audit-logs"):
            return {"total": 0, "items": []}
        if path.startswith("/api/v1/customers/") and path.endswith("/behavior"):
            return {
                "customer_id": "CUST-EMPTY",
                "behavioural_analysis_available": False,
                "history_status": "INSUFFICIENT_HISTORY",
                "insufficient_history": True,
                "baseline_reliable": False,
                "message": "No historical transactions exist.",
                "tx_count": 0,
            }
        if path == "/api/v1/models/performance":
            return {"models": [], "dataset_metadata": {}, "smote_cv_benchmark": {}, "eda_summary": {}}
        if path == "/api/v1/models/explainability/global":
            return {"features": [], "available": False, "limitations": []}
        if path == "/api/v1/models/drift":
            return {"status": "INSUFFICIENT_LIVE_SAMPLES", "message": "Need at least 15 transactions.", "features": []}
        if path == "/api/v1/models/monitoring":
            return {
                "prediction_distribution": {"status": "EMPTY", "probability_histogram": []},
                "data_and_feature_drift": {"status": "INSUFFICIENT_DATA", "message": "Need at least 15 transactions.", "features": [], "evidently": {"available": False, "engine": "scipy_psi_ks_fallback", "reason": "Empty test"}},
                "latency_telemetry": {"api_latency_ms": {"count": 0}, "inference_latency_ms": {"count": 0}},
                "api_error_telemetry": {"api_requests_total": 0, "api_error_rate": 0.0, "api_error_count": 0, "api_5xx_count": 0, "recent_api_errors": []},
                "labeled_performance": {"status": "AWAITING_LABELS", "labeled_count": 0, "recall": None, "false_positive_rate": None, "message": "Awaiting labels."},
                "alert_review_outcomes": {"total_alerts": 0},
                "health_alerts": [],
            }
        if path == "/api/v1/models/mlflow/runs":
            return {"experiment_name": "SentinelAI-Fraud-Detection", "runs": []}
        if path == "/api/v1/models/mlflow/registry":
            return {"registered_model_name": "SentinelAI_Fraud_Detector", "versions": []}
        if path == "/api/v1/models/integrity":
            return {"model_name": "none", "integrity": {"status": "MISSING_MANIFEST", "actual_sha256": ""}}
        if path.startswith("/api/v1/graph/entity/"):
            return {
                "customer_id": "CUST-EMPTY",
                "graph_risk_score": 0,
                "connected_component_size": 0,
                "shared_device_customers": [],
                "shared_ip_customers": [],
                "indicators": [],
                "ego_subgraph": {"nodes": [], "edges": []},
            }
        if path == "/api/v1/health":
            return _populated_api_handler(method, path)
        raise AssertionError(f"Unhandled empty mock: {path}")

    monkeypatch.setattr(SentinelAPIClient, "_request", empty_request)
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    at.sidebar.button[0].click().run()
    assert not at.exception

    for sec_name in (
        "Overview",
        "Transaction Analysis",
        "Fraud Alerts",
        "Transactions",
        "Customers",
        "System & Models",
    ):
        nav_radio = next(r for r in at.sidebar.radio if r.label == "Navigation")
        nav_radio.set_value(sec_name).run()
        assert not at.exception, f"Empty state exception on {sec_name}"

    # Verify graceful API failure surfaces error state without unhandled traceback
    def failing_request(self: SentinelAPIClient, method: str, path: str, **kwargs: Any) -> Any:
        if path == "/api/v1/auth/login":
            return _populated_api_handler(method, path)
        raise SentinelAPIError("API 503: database unavailable", status_code=503)

    monkeypatch.setattr(SentinelAPIClient, "_request", failing_request)
    nav_radio = next(r for r in at.sidebar.radio if r.label == "Navigation")
    nav_radio.set_value("Overview").run()
    assert not at.exception
    assert any("503" in err.value for err in at.error)
