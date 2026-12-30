"""Phase 8 FastAPI Backend Tests: Contract Fields, DI Overrides, Rate Limiting, Auth & OpenAPI."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from backend.app.api.deps import get_inference_engine_dep
from backend.app.core.config import get_settings
from backend.app.main import app
from ml.config import MLConfig
from ml.inference.risk_engine import FraudInferenceEngine


async def _login_admin(client) -> str:
    resp = await client.post(
        "/api/v1/auth/login",
        json={"email": "admin@sentinelai.dev", "password": "SentinelAdmin!2026"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


@pytest.mark.asyncio
async def test_openapi_swagger_and_middleware_headers(api_client) -> None:
    docs = await api_client.get("/docs")
    assert docs.status_code == 200
    assert "X-Request-ID" in docs.headers
    assert "X-Process-Time-Ms" in docs.headers

    schema = await api_client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    for required_path in (
        "/api/v1/transactions/analyze",
        "/api/v1/transactions/batch",
        "/api/v1/transactions",
        "/api/v1/transactions/{transaction_id}",
        "/api/v1/fraud/alerts",
        "/api/v1/analytics/overview",
        "/api/v1/models/performance",
        "/api/v1/health",
    ):
        assert required_path in paths


@pytest.mark.asyncio
async def test_transaction_analysis_returns_all_required_phase8_fields(api_client) -> None:
    if not MLConfig().bundle_path.exists():
        pytest.skip("Trained model bundle not yet built.")

    token = await _login_admin(api_client)
    headers = {"Authorization": f"Bearer {token}"}

    resp = await api_client.post(
        "/api/v1/transactions/analyze",
        headers=headers,
        json={
            "transaction_id": "TX-PHASE8-001",
            "customer_id": "CUST-PHASE8-A",
            "amount": 115.25,
            "timestamp": datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc).isoformat(),
            "merchant_id": "MRC-RET-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.22",
        },
    )
    assert resp.status_code == 200, resp.text
    assert "X-RateLimit-Remaining" in resp.headers
    body = resp.json()

    for field in (
        "transaction_id",
        "fraud_probability",
        "risk_score",
        "risk_category",
        "prediction_result",
        "shap_explanation",
        "analyzed_at",
    ):
        assert field in body and body[field] is not None

    assert body["transaction_id"] == "TX-PHASE8-001"
    assert body["prediction_result"] in ("Fraud", "Suspicious", "Genuine")
    assert body["risk_score_is_calibrated_probability"] is False

    # Confirm GET /api/v1/transactions/{id} preserves the same Phase 8 contract
    detail = await api_client.get("/api/v1/transactions/TX-PHASE8-001", headers=headers)
    assert detail.status_code == 200
    d_body = detail.json()
    assert d_body["prediction_result"] == body["prediction_result"]
    assert d_body["analyzed_at"] is not None
    assert "top_risk_factors" in d_body["shap_explanation"]


@pytest.mark.asyncio
async def test_dependency_injection_override_and_missing_model_503(api_client, tmp_path) -> None:
    token = await _login_admin(api_client)
    headers = {"Authorization": f"Bearer {token}"}

    missing_engine = FraudInferenceEngine(bundle_path=tmp_path / "nonexistent.joblib")
    app.dependency_overrides[get_inference_engine_dep] = lambda: missing_engine
    try:
        resp = await api_client.post(
            "/api/v1/transactions/analyze",
            headers=headers,
            json={
                "transaction_id": "TX-PHASE8-DI-503",
                "customer_id": "CUST-PHASE8-DI",
                "amount": 90.0,
                "merchant_id": "MRC-RET-01",
                "payment_method": "credit_card",
                "device_info": "Chrome / macOS",
                "location": "London, UK",
                "ip_address": "203.0.113.40",
            },
        )
        assert resp.status_code == 503
        assert resp.json()["error"] == "http_error"
    finally:
        app.dependency_overrides.pop(get_inference_engine_dep, None)


@pytest.mark.asyncio
async def test_rate_limiting_returns_429_when_quota_exceeded(api_client) -> None:
    token = await _login_admin(api_client)
    headers = {"Authorization": f"Bearer {token}"}

    settings = get_settings()
    orig_limit = settings.rate_limit_requests
    settings.rate_limit_requests = 2
    try:
        # Exhaust limit with lightweight authenticated GET requests
        statuses = []
        for _ in range(5):
            r = await api_client.get("/api/v1/transactions?limit=1", headers=headers)
            statuses.append(r.status_code)
        assert 429 in statuses
    finally:
        settings.rate_limit_requests = orig_limit


@pytest.mark.asyncio
async def test_404_and_401_error_handling(api_client) -> None:
    unauth = await api_client.get("/api/v1/transactions")
    assert unauth.status_code == 401

    token = await _login_admin(api_client)
    not_found = await api_client.get(
        "/api/v1/transactions/NONEXISTENT-TX-999",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert not_found.status_code == 404
    assert not_found.json()["error"] == "http_error"

    invalid_tx = await api_client.post(
        "/api/v1/transactions/analyze",
        headers={"Authorization": f"Bearer {token}"},
        json={"transaction_id": "X", "customer_id": "CUST-1", "amount": -5},
    )
    assert invalid_tx.status_code == 422
    val_body = invalid_tx.json()
    assert val_body["error"] == "validation_error"
    assert "amount" in val_body["message"]

    alerts_page = await api_client.get(
        "/api/v1/fraud/alerts?limit=5&offset=0",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert alerts_page.status_code == 200
    assert "total" in alerts_page.json() and "items" in alerts_page.json()
