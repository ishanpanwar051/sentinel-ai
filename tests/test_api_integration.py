"""API integration tests covering auth, RBAC, scoring, alerts, behavioural profiling, and analytics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ml.config import MLConfig


async def _login(client, email: str, password: str) -> str:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


@pytest.mark.asyncio
async def test_health_endpoint(api_client) -> None:
    resp = await api_client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["database"]["connected"] is True
    assert "redis" in data
    assert "ml_engine" in data


@pytest.mark.asyncio
async def test_auth_registration_prevents_role_escalation_and_rbac_enforced(api_client) -> None:
    reg = await api_client.post(
        "/api/v1/auth/register",
        json={
            "email": "newuser@example.com",
            "full_name": "New Viewer",
            "password": "StrongPassword123!",
            "role": "admin",  # attempt escalation
        },
    )
    assert reg.status_code == 201
    assert reg.json()["role"] == "viewer"

    bad_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "newuser@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    viewer_token = await _login(api_client, "newuser@example.com", "StrongPassword123!")
    me_resp = await api_client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {viewer_token}"}
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["role"] == "viewer"

    # Viewer should be forbidden from triggering transaction analysis
    forbidden = await api_client.post(
        "/api/v1/transactions/analyze",
        headers={"Authorization": f"Bearer {viewer_token}"},
        json={
            "transaction_id": "TX-FORBID-1",
            "customer_id": "CUST-RBAC",
            "amount": 50.0,
            "merchant_id": "MRC-RET-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15",
            "location": "New York, US",
            "ip_address": "198.51.10.5",
        },
    )
    assert forbidden.status_code == 403


@pytest.mark.asyncio
async def test_input_validation_errors(api_client) -> None:
    analyst_token = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    bad_payload = {
        "transaction_id": "TX-BAD-1",
        "customer_id": "CUST-1",
        "amount": -25.0,  # invalid negative amount
        "merchant_id": "MRC-RET-01",
        "payment_method": "credit_card",
        "device_info": "iPhone 15",
        "location": "New York, US",
        "ip_address": "invalid_ip",
    }
    resp = await api_client.post(
        "/api/v1/transactions/analyze",
        headers={"Authorization": f"Bearer {analyst_token}"},
        json=bad_payload,
    )
    assert resp.status_code == 422
    assert resp.json()["error"] == "validation_error"


@pytest.mark.asyncio
async def test_end_to_end_scoring_behaviour_alerts_and_human_blocking(api_client) -> None:
    if not MLConfig().bundle_path.exists():
        pytest.skip("Trained model bundle not available yet.")

    analyst_token = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    headers = {"Authorization": f"Bearer {analyst_token}"}
    base_time = datetime(2026, 11, 20, 13, 0, tzinfo=timezone.utc)

    # 1. Cold start customer transaction -> behavioural analysis unavailable
    r1 = await api_client.post(
        "/api/v1/transactions/analyze",
        headers=headers,
        json={
            "transaction_id": "TX-API-001",
            "customer_id": "CUST-API-100",
            "amount": 64.50,
            "timestamp": base_time.isoformat(),
            "merchant_id": "MRC-GROC-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.42",
        },
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["behavioural_analysis"]["behavioural_analysis_available"] is False
    assert d1["behavioural_analysis"]["status"] == "UNAVAILABLE_NO_HISTORY"

    # 2. Duplicate transaction ID rejected with 409
    dup = await api_client.post(
        "/api/v1/transactions/analyze",
        headers=headers,
        json={
            "transaction_id": "TX-API-001",
            "customer_id": "CUST-API-100",
            "amount": 64.50,
            "timestamp": base_time.isoformat(),
            "merchant_id": "MRC-GROC-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15 Pro / iOS 18",
            "location": "New York, US",
            "ip_address": "198.51.10.42",
        },
    )
    assert dup.status_code == 409

    # 3. Batch normal baseline build + anomalous takeover transaction
    batch_resp = await api_client.post(
        "/api/v1/transactions/batch",
        headers=headers,
        json={
            "transactions": [
                {
                    "transaction_id": "TX-API-002",
                    "customer_id": "CUST-API-100",
                    "amount": 52.00,
                    "timestamp": (base_time + timedelta(days=1)).isoformat(),
                    "merchant_id": "MRC-DIN-01",
                    "payment_method": "credit_card",
                    "device_info": "iPhone 15 Pro / iOS 18",
                    "location": "New York, US",
                    "ip_address": "198.51.10.42",
                },
                {
                    "transaction_id": "TX-API-003",
                    "customer_id": "CUST-API-100",
                    "amount": 78.25,
                    "timestamp": (base_time + timedelta(days=2)).isoformat(),
                    "merchant_id": "MRC-RET-01",
                    "payment_method": "credit_card",
                    "device_info": "iPhone 15 Pro / iOS 18",
                    "location": "New York, US",
                    "ip_address": "198.51.10.42",
                },
                {
                    "transaction_id": "TX-API-004",
                    "customer_id": "CUST-API-100",
                    "amount": 4200.00,
                    "timestamp": (base_time + timedelta(days=2, hours=13)).replace(hour=3).isoformat(),
                    "merchant_id": "MRC-CRP-01",
                    "payment_method": "crypto_gateway",
                    "device_info": "Headless Chromium / Automated",
                    "location": "Lagos, NG",
                    "ip_address": "198.19.40.88",
                    "failed_attempts_last_24h": 4,
                },
            ]
        },
    )
    assert batch_resp.status_code == 200, batch_resp.text
    batch_data = batch_resp.json()
    assert batch_data["total_processed"] == 3
    takeover = batch_data["results"][-1]
    assert takeover["transaction_id"] == "TX-API-004"
    assert takeover["behavioural_analysis"]["behavioural_analysis_available"] is True
    assert takeover["risk_score"] >= 70
    assert takeover["risk_category"] == "High Risk"
    assert takeover["alert_created"] is True
    alert_id = takeover["alert_id"]

    # 4. Simulated blocking MUST fail without explicit human approval confirmation
    no_confirm = await api_client.post(
        f"/api/v1/fraud/alerts/{alert_id}/decision",
        headers=headers,
        json={"decision": "simulated_blocked", "confirm_human_approval": False},
    )
    assert no_confirm.status_code == 400

    # 5. Simulated blocking succeeds WITH explicit human approval
    confirmed = await api_client.post(
        f"/api/v1/fraud/alerts/{alert_id}/decision",
        headers=headers,
        json={
            "decision": "simulated_blocked",
            "confirm_human_approval": True,
            "notes": "Verified anomalous device and cross-border crypto transfer.",
        },
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["new_status"] == "simulated_blocked"
    assert "SIMULATION ONLY" in confirmed.json()["simulated_action_note"]

    # 6. Verify customer behaviour & unknown customer endpoints
    beh_known = await api_client.get("/api/v1/customers/CUST-API-100/behavior", headers=headers)
    assert beh_known.status_code == 200
    assert beh_known.json()["behavioural_analysis_available"] is True
    assert beh_known.json()["tx_count"] == 4

    beh_unknown = await api_client.get("/api/v1/customers/CUST-NONEXISTENT/behavior", headers=headers)
    assert beh_unknown.status_code == 200
    assert beh_unknown.json()["behavioural_analysis_available"] is False

    # 7. Verify transaction history, alerts, analytics overview, and model performance
    tx_list = await api_client.get("/api/v1/transactions", headers=headers)
    assert tx_list.status_code == 200
    assert tx_list.json()["total"] >= 4

    tx_detail = await api_client.get("/api/v1/transactions/TX-API-004", headers=headers)
    assert tx_detail.status_code == 200
    assert tx_detail.json()["status"] == "simulated_blocked"

    alerts = await api_client.get("/api/v1/fraud/alerts", headers=headers)
    assert alerts.status_code == 200
    assert alerts.json()["total"] >= 1

    overview = await api_client.get("/api/v1/analytics/overview", headers=headers)
    assert overview.status_code == 200
    ov = overview.json()
    assert ov["total_transactions"] >= 4
    assert ov["simulated_blocked_count"] >= 1

    models_perf = await api_client.get("/api/v1/models/performance", headers=headers)
    assert models_perf.status_code == 200
    models_data = models_perf.json()["models"]
    assert len(models_data) == 7

    # 8. Governance gate: analyst cannot promote model; admin cannot promote without explicit confirmation
    target_model_id = models_data[0]["id"]
    analyst_promo = await api_client.post(
        f"/api/v1/models/{target_model_id}/promote",
        headers=headers,
        json={"confirm_validation_passed": True},
    )
    assert analyst_promo.status_code == 403

    admin_token = await _login(api_client, "admin@sentinelai.dev", "SentinelAdmin!2026")
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    unconfirmed_promo = await api_client.post(
        f"/api/v1/models/{target_model_id}/promote",
        headers=admin_headers,
        json={"confirm_validation_passed": False},
    )
    assert unconfirmed_promo.status_code == 400

    # Audit logs accessible to admin/analyst and recorded actions
    audit_resp = await api_client.get("/api/v1/analytics/audit-logs", headers=admin_headers)
    assert audit_resp.status_code == 200
    actions = {item["action"] for item in audit_resp.json()["items"]}
    assert "ALERT_REVIEW_DECISION" in actions
    assert "ANALYZE_TRANSACTION" in actions
