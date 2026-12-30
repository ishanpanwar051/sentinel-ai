"""Unit and API tests for Phase 3 NetworkX Graph-Based Fraud Intelligence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ml.graph.builder import build_entity_graph
from ml.graph.features import analyze_customer_entity_network, compute_graph_overview


def _sample_ring_transactions() -> list[dict]:
    t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    return [
        {
            "transaction_id": "TX-G1",
            "customer_id": "CUST-A",
            "timestamp": t0,
            "amount": 500.0,
            "merchant_id": "MRC-CRP-01",
            "payment_method": "crypto_gateway",
            "device_info": "Shared-Bot-Device-X",
            "ip_address": "198.51.100.77",
            "is_fraud_predicted": True,
            "risk_score": 88,
        },
        {
            "transaction_id": "TX-G2",
            "customer_id": "CUST-B",
            "timestamp": t0 + timedelta(minutes=5),
            "amount": 900.0,
            "merchant_id": "MRC-CRP-01",
            "payment_method": "crypto_gateway",
            "device_info": "Shared-Bot-Device-X",
            "ip_address": "198.51.100.77",
            "is_fraud_predicted": False,
            "risk_score": 45,
        },
        {
            "transaction_id": "TX-G3",
            "customer_id": "CUST-C",
            "timestamp": t0 + timedelta(minutes=20),
            "amount": 40.0,
            "merchant_id": "MRC-GROC-01",
            "payment_method": "credit_card",
            "device_info": "iPhone-15-Clean",
            "ip_address": "192.0.2.15",
            "is_fraud_predicted": False,
            "risk_score": 5,
        },
    ]


def test_graph_detects_shared_device_and_ip_without_auto_labeling() -> None:
    txs = _sample_ring_transactions()
    g = build_entity_graph(txs)
    ov = compute_graph_overview(g)

    assert ov["status"] == "AVAILABLE"
    assert ov["auto_labeled_fraud"] is False
    assert len(ov["shared_devices"]) == 1
    assert ov["shared_devices"][0]["entity"] == "Shared-Bot-Device-X"
    assert set(ov["shared_devices"][0]["connected_customers"]) == {"CUST-A", "CUST-B"}
    assert len(ov["shared_ips"]) == 1
    assert len(ov["suspicious_clusters"]) >= 1

    rep_b = analyze_customer_entity_network(g, "CUST-B")
    assert rep_b["auto_labeled_fraud"] is False
    assert "CUST-A" in rep_b["shared_device_customers"]
    assert "CUST-A" in rep_b["flagged_linked_customers"]
    assert rep_b["graph_risk_score"] > 0

    rep_c = analyze_customer_entity_network(g, "CUST-C")
    assert rep_c["graph_risk_score"] == 0
    assert rep_c["shared_device_customers"] == []


def test_graph_respects_exclude_transaction_and_empty() -> None:
    empty_ov = compute_graph_overview(build_entity_graph([]))
    assert empty_ov["status"] == "EMPTY"
    assert empty_ov["auto_labeled_fraud"] is False

    g_excl = build_entity_graph(_sample_ring_transactions(), exclude_transaction_id="TX-G1")
    assert g_excl.graph["transaction_count"] == 2
    assert not g_excl.has_node("customer:CUST-A")


@pytest.mark.asyncio
async def test_graph_api_endpoints_require_auth_and_return_advisory_data(api_client) -> None:
    unauth = await api_client.get("/api/v1/graph/overview")
    assert unauth.status_code == 401

    login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "viewer@sentinelai.dev", "password": "SentinelViewer!2026"},
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    ov = await api_client.get("/api/v1/graph/overview", headers=headers)
    assert ov.status_code == 200
    assert ov.json()["auto_labeled_fraud"] is False

    ent = await api_client.get("/api/v1/graph/entity/UNKNOWN-CUST-99", headers=headers)
    assert ent.status_code == 200
    assert ent.json()["status"] == "NOT_IN_GRAPH"
    assert ent.json()["auto_labeled_fraud"] is False
