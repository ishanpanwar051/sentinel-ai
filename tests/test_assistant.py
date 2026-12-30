"""Unit and API tests for Phase 6 Fraud Investigation Assistant & TF-IDF Policy RAG."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from backend.app.services.assistant_service import retrieve_relevant_policies
from ml.config import MLConfig


def test_policy_retriever_matches_shared_device_and_escalation_sops() -> None:
    hits = retrieve_relevant_policies("High Risk shared device ip cluster manual review human approval", top_k=2)
    assert len(hits) == 2
    files = {h["source_file"] for h in hits}
    assert any("device_sharing_review.md" in f or "high_risk_escalation.md" in f or "human_approval_gate.md" in f for f in files)
    assert all(h["relevance_score"] > 0 for h in hits)


@pytest.mark.asyncio
async def test_assistant_api_rbac_citations_and_no_autoblock(api_client) -> None:
    if not MLConfig().bundle_path.exists():
        pytest.skip("Model bundle not trained.")

    viewer_tok = (
        await api_client.post(
            "/api/v1/auth/login",
            json={"email": "viewer@sentinelai.dev", "password": "SentinelViewer!2026"},
        )
    ).json()["access_token"]
    analyst_tok = (
        await api_client.post(
            "/api/v1/auth/login",
            json={"email": "analyst@sentinelai.dev", "password": "SentinelAnalyst!2026"},
        )
    ).json()["access_token"]

    # Viewer forbidden from invoking investigation assistant
    v_resp = await api_client.post(
        "/api/v1/assistant/investigate/TX-NONE",
        headers={"Authorization": f"Bearer {viewer_tok}"},
    )
    assert v_resp.status_code == 403

    # Persist one transaction as analyst
    a_headers = {"Authorization": f"Bearer {analyst_tok}"}
    tx_id = "TX-ASST-TEST-01"
    sc = await api_client.post(
        "/api/v1/transactions/analyze",
        headers=a_headers,
        json={
            "transaction_id": tx_id,
            "customer_id": "CUST-ASST-01",
            "amount": 2400.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "merchant_id": "MRC-CRP-99",
            "payment_method": "crypto_gateway",
            "device_info": "Headless Chromium / Bot",
            "location": "Lagos, NG",
            "ip_address": "198.19.10.22",
            "failed_attempts_last_24h": 3,
            "include_counterfactuals": True,
        },
    )
    assert sc.status_code == 200, sc.text
    sc_body = sc.json()
    assert "model_disagreement" in sc_body
    assert "uncertainty" in sc_body
    assert sc_body["counterfactuals"]["hypothetical"] is True

    rep = await api_client.post(f"/api/v1/assistant/investigate/{tx_id}", headers=a_headers)
    assert rep.status_code == 200, rep.text
    body = rep.json()
    assert body["transaction_id"] == tx_id
    assert body["auto_block_executed"] is False
    assert body["requires_human_approval"] is True
    assert len(body["observed_facts"]) >= 2
    assert body["workflow_trace"] == [
        "gather_tx",
        "gather_history",
        "gather_graph",
        "retrieve_policies",
        "synthesize_report",
    ]
    assert len(body["matched_policies"]) >= 1
