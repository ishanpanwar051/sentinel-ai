"""Tests for demo Auto-Pilot stream safeguards, cached briefs, and CSV batch upload."""

from __future__ import annotations

import pytest

from backend.app.services.auto_stream import DemoAutoStreamService


async def _login(client, email: str, password: str) -> str:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


def test_auto_stream_refuses_to_start_in_test_or_production(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.core.config import get_settings

    svc = DemoAutoStreamService()
    for env_name in ("test", "production"):
        monkeypatch.setenv("ENVIRONMENT", env_name)
        monkeypatch.setenv("DEMO_MODE", "true")
        monkeypatch.setenv("ENABLE_DEMO_AUTO_STREAM", "true")
        get_settings.cache_clear()
        svc.start_if_allowed()
        assert svc.status()["enabled"] is False
        assert svc.status()["running"] is False

    monkeypatch.setenv("ENVIRONMENT", "test")
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_stream_endpoints_and_csv_upload_workflow(api_client) -> None:
    viewer_tok = await _login(api_client, "viewer@sentinelai.dev", "SentinelViewer!2026")
    analyst_tok = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    hv = {"Authorization": f"Bearer {viewer_tok}"}
    ha = {"Authorization": f"Bearer {analyst_tok}"}

    st = await api_client.get("/api/v1/analytics/stream/status", headers=hv)
    assert st.status_code == 200
    assert "running" in st.json() and "max_events" in st.json()

    tog_vwr = await api_client.post("/api/v1/analytics/stream/toggle?paused=true", headers=hv)
    assert tog_vwr.status_code == 403

    tog_ok = await api_client.post("/api/v1/analytics/stream/toggle?paused=true", headers=ha)
    assert tog_ok.status_code == 200
    assert tog_ok.json()["paused"] is True

    # Missing cached brief returns clean available=false JSON (no 404 noise)
    br = await api_client.get("/api/v1/assistant/brief/TXN-NO-SUCH", headers=hv)
    assert br.status_code == 200
    assert br.json()["available"] is False

    csv_body = (
        "transaction_id,customer_id,amount,payment_method,device_info,location,ip_address,failed_attempts_last_24h\n"
        'TXN-CSV-T1,CUST-CSV-1,49.50,credit_card,iPhone 15,"New York, US",198.51.10.22,0\n'
        'TXN-CSV-T2,CUST-CSV-2,3900.00,crypto_gateway,Headless Chromium,"Lagos, NG",198.19.40.88,4\n'
        "TXN-CSV-BAD,CUST-CSV-3,not_a_number,credit_card,iPhone 15,US,198.51.10.22,0\n"
    ).encode("utf-8")

    # Viewer forbidden from CSV upload
    up_vwr = await api_client.post(
        "/api/v1/transactions/upload-csv",
        headers=hv,
        files={"file": ("sample.csv", csv_body, "text/csv")},
    )
    assert up_vwr.status_code == 403

    # Analyst uploads mixed valid + invalid CSV -> valid rows succeed, bad row reported cleanly
    up_ok = await api_client.post(
        "/api/v1/transactions/upload-csv",
        headers=ha,
        files={"file": ("sample.csv", csv_body, "text/csv")},
    )
    assert up_ok.status_code == 200, up_ok.text
    body = up_ok.json()
    assert body["total_rows"] == 3
    assert body["processed_count"] == 2
    assert body["error_count"] == 1
    assert sum(body["summary"].values()) == 2
