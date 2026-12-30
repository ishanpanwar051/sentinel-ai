"""Regression tests covering QA fixes BUG-03, BUG-05/SEC-03, BUG-06/SEC-04, BUG-09, BUG-15, BUG-19, BUG-21, SEC-01/02."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.core.policy import classify_5tier, validate_policy_payload
from backend.app.schemas.contracts import TransactionAnalyzeRequest
from ml.graph.service import GraphIntelligenceService
from ml.mlops.monitoring import check_evidently_availability


async def _login(client, email: str, password: str) -> str:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


# ---------------------------------------------------------------------------
# BUG-03: Configurable 5-tier risk policy boundaries
# ---------------------------------------------------------------------------
def test_risk_policy_boundary_classification() -> None:
    policy = validate_policy_payload(
        {"very_low_max": 20, "low_max": 40, "medium_max": 60, "high_max": 80, "currency_symbol": "INR"}
    )
    assert policy["human_approval_required_for_block"] is True
    assert classify_5tier(0, policy)["tier"] == "Very Low"
    assert classify_5tier(20, policy)["tier"] == "Very Low"
    assert classify_5tier(21, policy)["tier"] == "Low"
    assert classify_5tier(40, policy)["tier"] == "Low"
    assert classify_5tier(41, policy)["tier"] == "Medium"
    assert classify_5tier(60, policy)["tier"] == "Medium"
    assert classify_5tier(61, policy)["tier"] == "High"
    assert classify_5tier(80, policy)["tier"] == "High"
    assert classify_5tier(81, policy)["tier"] == "Critical"
    assert classify_5tier(100, policy)["tier"] == "Critical"


def test_risk_policy_rejects_non_monotonic_thresholds() -> None:
    with pytest.raises(ValueError):
        validate_policy_payload({"very_low_max": 50, "low_max": 40, "medium_max": 60, "high_max": 80})


# ---------------------------------------------------------------------------
# BUG-06 / SEC-04: Strict IPv4/IPv6 validation via stdlib ipaddress
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_ip", ["notanip", "999.999.999.999", "256.1.1.1", "1.2.3", "bad:ip:zz"])
def test_ip_validation_rejects_malformed_addresses(bad_ip: str) -> None:
    with pytest.raises(ValidationError):
        TransactionAnalyzeRequest(
            transaction_id="TX-IP-BAD",
            customer_id="CUST-1",
            amount=10.0,
            merchant_id="MRC-1",
            payment_method="credit_card",
            device_info="iPhone 15",
            location="New York, US",
            ip_address=bad_ip,
        )


@pytest.mark.parametrize("good_ip", ["198.51.10.22", "103.21.44.10", "2001:db8::1", "::1"])
def test_ip_validation_accepts_valid_addresses(good_ip: str) -> None:
    obj = TransactionAnalyzeRequest(
        transaction_id="TX-IP-OK",
        customer_id="CUST-1",
        amount=10.0,
        merchant_id="MRC-1",
        payment_method="credit_card",
        device_info="iPhone 15",
        location="New York, US",
        ip_address=good_ip,
    )
    assert obj.ip_address == good_ip


# ---------------------------------------------------------------------------
# BUG-09: Metadata-only cached Evidently probe (non-blocking)
# ---------------------------------------------------------------------------
def test_evidently_probe_is_cached_and_fast() -> None:
    first = check_evidently_availability()
    second = check_evidently_availability()
    assert first == second
    assert "engine" in first


# ---------------------------------------------------------------------------
# BUG-21: GraphIntelligenceService overview caching & invalidation
# ---------------------------------------------------------------------------
def test_graph_overview_caches_and_invalidates_cleanly() -> None:
    svc = GraphIntelligenceService(ttl_seconds=60.0)
    txs = [
        {
            "transaction_id": "TX-G1",
            "customer_id": "C-1",
            "timestamp": "2026-12-30T10:00:00+00:00",
            "amount": 100.0,
            "merchant_id": "M-1",
            "payment_method": "credit_card",
            "device_info": "DEV-SHARED",
            "ip_address": "198.51.10.1",
            "is_fraud_predicted": True,
            "risk_score": 90,
        },
        {
            "transaction_id": "TX-G2",
            "customer_id": "C-2",
            "timestamp": "2026-12-30T10:05:00+00:00",
            "amount": 200.0,
            "merchant_id": "M-1",
            "payment_method": "credit_card",
            "device_info": "DEV-SHARED",
            "ip_address": "198.51.10.2",
            "is_fraud_predicted": False,
            "risk_score": 10,
        },
    ]
    ov1 = svc.overview(txs, top_k=5, marker=(2, "TX-G2"))
    ov2 = svc.overview(txs, top_k=5, marker=(2, "TX-G2"))
    assert ov1 is ov2
    assert ov1["transaction_count"] == 2
    assert len(ov1["shared_devices"]) == 1

    svc.invalidate()
    ov3 = svc.overview(txs[:1], top_k=5, marker=(1, "TX-G1"))
    assert ov3 is not ov1
    assert ov3["transaction_count"] == 1
    assert len(ov3["shared_devices"]) == 0


# ---------------------------------------------------------------------------
# End-to-end API regression checks: SEC-01/02, BUG-05/06/15/19, policy sync
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_health_redaction_policy_audit_csv_and_assistant(api_client) -> None:
    admin_tok = await _login(api_client, "admin@sentinelai.dev", "SentinelAdmin!2026")
    analyst_tok = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    ha = {"Authorization": f"Bearer {admin_tok}"}
    han = {"Authorization": f"Bearer {analyst_tok}"}

    # SEC-01: public /health hides local filesystem paths & ROC/PR curve dumps
    h = await api_client.get("/api/v1/health")
    assert h.status_code == 200
    h_text = h.text
    assert "manifest_path" not in h_text
    assert "tracking_uri" not in h_text
    assert '"curves"' not in h_text

    # BUG-06 API: invalid IPv4 rejected with 422
    bad_ip_res = await api_client.post(
        "/api/v1/transactions/analyze",
        headers=ha,
        json={
            "transaction_id": "TX-IP-999",
            "customer_id": "CUST-QA",
            "amount": 25.0,
            "merchant_id": "M-1",
            "payment_method": "credit_card",
            "device_info": "iPhone",
            "location": "New York, US",
            "ip_address": "999.999.999.999",
        },
    )
    assert bad_ip_res.status_code == 422

    # BUG-05 / SEC-03: policy validation + RBAC + before/after audit log
    assert (await api_client.put("/api/v1/analytics/settings/policy", headers=han, json={
        "very_low_max": 15, "low_max": 35, "medium_max": 55, "high_max": 75, "currency_symbol": "USD"
    })).status_code == 403
    assert (await api_client.put("/api/v1/analytics/settings/policy", headers=ha, json={
        "very_low_max": 15
    })).status_code == 422
    upd = await api_client.put(
        "/api/v1/analytics/settings/policy",
        headers=ha,
        json={"very_low_max": 15, "low_max": 35, "medium_max": 55, "high_max": 75, "currency_symbol": "INR"},
    )
    assert upd.status_code == 200
    assert upd.json()["human_approval_required_for_block"] is True

    audits = (await api_client.get("/api/v1/analytics/audit-logs?limit=20", headers=ha)).json()["items"]
    pol_audit = next((a for a in audits if a["action"] == "RISK_POLICY_UPDATED"), None)
    assert pol_audit is not None
    assert "previous_policy" in pol_audit["details"] and "new_policy" in pol_audit["details"]

    # BUG-03: analyze returns additive risk_tier_5 & policy_action matching policy
    ok1 = await api_client.post(
        "/api/v1/transactions/analyze",
        headers=ha,
        json={
            "transaction_id": "TX-QA-POL-1",
            "customer_id": "CUST-QA-P1",
            "amount": 35.0,
            "merchant_id": "MRC-GROC-01",
            "payment_method": "credit_card",
            "device_info": "iPhone 15",
            "location": "New York, US",
            "ip_address": "198.51.10.22",
        },
    )
    ok2 = await api_client.post(
        "/api/v1/transactions/analyze",
        headers=ha,
        json={
            "transaction_id": "TX-QA-POL-2",
            "customer_id": "CUST-QA-P2",
            "amount": 4500.0,
            "merchant_id": "MRC-CRP-99",
            "payment_method": "crypto_gateway",
            "device_info": "Headless Chromium / Automated",
            "location": "Lagos, NG",
            "ip_address": "198.19.40.88",
            "failed_attempts_last_24h": 4,
        },
    )
    assert ok1.status_code == 200 and ok2.status_code == 200
    assert ok1.json()["risk_tier_5"] in {"Very Low", "Low", "Medium", "High", "Critical"}
    assert ok2.json()["policy_action"] is not None

    # Restore default policy cleanly
    await api_client.put(
        "/api/v1/analytics/settings/policy",
        headers=ha,
        json={"very_low_max": 20, "low_max": 40, "medium_max": 60, "high_max": 80, "currency_symbol": "USD"},
    )

    # BUG-19: CSV rejects invalid payment_method & duplicate IDs instead of silently mutating
    csv_bad = (
        "transaction_id,customer_id,amount,payment_method,currency\n"
        "TX-CSV-OK1,CUST-C1,25.00,credit_card,USD\n"
        "TX-CSV-BADPM,CUST-C1,30.00,fake_coin,USD\n"
        "TX-CSV-OK1,CUST-C1,25.00,credit_card,USD\n"
        "TX-CSV-BADCCY,CUST-C1,15.00,credit_card,EUR\n"
    ).encode("utf-8")
    csv_res = await api_client.post(
        "/api/v1/transactions/upload-csv",
        headers=ha,
        files={"file": ("strict.csv", csv_bad, "text/csv")},
    )
    assert csv_res.status_code == 200
    cb = csv_res.json()
    assert cb["processed_count"] == 1
    assert cb["error_count"] == 3

    # BUG-15: AI Assistant compare, today summary, and gibberish fallback
    cmp_res = (
        await api_client.post(
            "/api/v1/assistant/chat",
            headers=ha,
            json={"message": "Compare TX-QA-POL-1 and TX-QA-POL-2"},
        )
    ).json()
    assert cmp_res["intent"] == "compare_transactions"
    assert cmp_res["auto_block_executed"] is False
    assert "TX-QA-POL-1" in cmp_res["reply"] and "TX-QA-POL-2" in cmp_res["reply"]

    td_res = (
        await api_client.post(
            "/api/v1/assistant/chat",
            headers=ha,
            json={"message": "Summarize today's fraud activity"},
        )
    ).json()
    assert td_res["intent"] == "today_summary"

    gib_res = (
        await api_client.post(
            "/api/v1/assistant/chat",
            headers=ha,
            json={"message": "asdfqwer gibberish xyz"},
        )
    ).json()
    assert gib_res["intent"] == "unrecognized"
