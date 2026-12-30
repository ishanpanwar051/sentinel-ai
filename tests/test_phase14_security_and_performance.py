"""Security, RBAC, input hardening, rate-limit, concurrency & latency audit tests (Phase 14)."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from datetime import datetime, timedelta, timezone

import jwt
import pytest

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import create_access_token, hash_password, verify_password
from ml.config import MLConfig
from ml.inference.risk_engine import FraudInferenceEngine


async def _login(client, email: str, password: str) -> str:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


@pytest.mark.asyncio
async def test_sql_injection_payloads_rejected_and_parameterized(api_client) -> None:
    token = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Payload ID regex rejects SQL injection syntax with 422 before hitting SQL/ML layers
    sqli_analyze = await api_client.post(
        "/api/v1/transactions/analyze",
        headers=headers,
        json={
            "transaction_id": "TX-1' OR '1'='1",
            "customer_id": "CUST-1; DROP TABLE users;--",
            "amount": 50.0,
            "merchant_id": "MRC-1",
            "payment_method": "credit_card",
            "device_info": "Chrome",
            "location": "New York, US",
            "ip_address": "198.51.10.1",
        },
    )
    assert sqli_analyze.status_code == 422

    # 2. Parameterized SQLAlchemy filters safely handle SQLi strings in query params without leakage or 500
    sqli_filter = await api_client.get(
        "/api/v1/transactions",
        headers=headers,
        params={"customer_id": "' OR 1=1 --"},
    )
    assert sqli_filter.status_code == 200
    assert sqli_filter.json()["total"] == 0

    sqli_cust = await api_client.get(
        "/api/v1/customers/' UNION SELECT * FROM users --/behavior",
        headers=headers,
    )
    assert sqli_cust.status_code == 200
    assert sqli_cust.json()["behavioural_analysis_available"] is False


@pytest.mark.asyncio
async def test_jwt_security_alg_none_tampering_expiry_and_secret_policy(api_client) -> None:
    # 1. Unsigned alg=none token rejected
    hdr_b64 = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).rstrip(b"=").decode()
    pld_b64 = (
        base64.urlsafe_b64encode(
            json.dumps(
                {
                    "sub": "admin@sentinelai.dev",
                    "role": "admin",
                    "uid": 1,
                    "iat": int(time.time()),
                    "exp": int(time.time()) + 3600,
                }
            ).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    none_tok = f"{hdr_b64}.{pld_b64}."
    r_none = await api_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {none_tok}"})
    assert r_none.status_code == 401

    # 2. Wrong-secret forged token rejected
    forged = jwt.encode(
        {
            "sub": "admin@sentinelai.dev",
            "role": "admin",
            "uid": 1,
            "iat": int(time.time()),
            "exp": int(time.time()) + 3600,
        },
        "completely-wrong-attacker-key-value-123456789",
        algorithm="HS256",
    )
    r_forged = await api_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {forged}"})
    assert r_forged.status_code == 401

    # 3. Expired token rejected
    expired = create_access_token(
        subject="admin@sentinelai.dev",
        role="admin",
        user_id=1,
        expires_delta=timedelta(seconds=-10),
    )
    r_exp = await api_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert r_exp.status_code == 401

    # 4. Production secret & algorithm enforcement
    weak_prod = Settings(ENVIRONMENT="production", SECRET_KEY="short-weak-key")
    with pytest.raises(RuntimeError, match="weak/default SECRET_KEY"):
        weak_prod.validate_production_security()

    none_alg = Settings(ENVIRONMENT="production", SECRET_KEY="x" * 64, JWT_ALGORITHM="none")
    with pytest.raises(RuntimeError, match="JWT_ALGORITHM=none"):
        none_alg.validate_production_security()


@pytest.mark.asyncio
async def test_bcrypt_password_hashing_and_72_byte_boundary(api_client) -> None:
    d1 = hash_password("StrongPass!2026")
    d2 = hash_password("StrongPass!2026")
    assert d1 != d2  # Random per-user bcrypt salt
    assert d1.startswith("$2b$")
    assert verify_password("StrongPass!2026", d1) is True
    assert verify_password("WrongPass!2026", d1) is False

    with pytest.raises(ValueError, match="72 UTF-8 bytes"):
        hash_password("A" * 80)

    # Register endpoint returns clean 422 (NOT 500 ValueError) on >72 byte password
    too_long = await api_client.post(
        "/api/v1/auth/register",
        json={
            "email": "longpw@sentinelai.dev",
            "full_name": "Long Password User",
            "password": "P" * 75,
        },
    )
    assert too_long.status_code == 422
    assert too_long.json()["error"] == "validation_error"

    # Exactly 72 ASCII bytes succeeds cleanly
    exact_72 = "S" * 72
    ok_reg = await api_client.post(
        "/api/v1/auth/register",
        json={
            "email": "exact72@sentinelai.dev",
            "full_name": "Exact 72 User",
            "password": exact_72,
        },
    )
    assert ok_reg.status_code == 201
    tok = await _login(api_client, "exact72@sentinelai.dev", exact_72)
    assert len(tok) > 20


@pytest.mark.asyncio
async def test_rate_limit_cannot_be_bypassed_by_forged_headers_and_covers_token(api_client) -> None:
    from backend.app.database.redis_client import redis_service

    settings = get_settings()
    orig_limit = settings.rate_limit_requests
    settings.rate_limit_requests = 2
    redis_service._mem_rate.clear()
    try:
        statuses = []
        for idx in range(4):
            r = await api_client.post(
                "/api/v1/auth/token",
                data={"username": "nobody@sentinelai.dev", "password": "wrong"},
                headers={"Authorization": f"Bearer forged-attacker-header-{idx}"},
            )
            statuses.append(r.status_code)
        assert 429 in statuses, f"Forged Authorization headers bypassed /auth/token rate limit: {statuses}"
    finally:
        settings.rate_limit_requests = orig_limit
        redis_service._mem_rate.clear()


@pytest.mark.asyncio
async def test_security_headers_and_duplicate_batch_transaction_id_rejected(api_client) -> None:
    token = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    headers = {"Authorization": f"Bearer {token}"}

    h_resp = await api_client.get("/api/v1/health", headers=headers)
    assert h_resp.status_code == 200
    assert h_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert h_resp.headers["X-Frame-Options"] == "DENY"
    assert h_resp.headers["Referrer-Policy"] == "no-referrer"
    assert "no-store" in h_resp.headers["Cache-Control"]

    dup_batch = await api_client.post(
        "/api/v1/transactions/batch",
        headers=headers,
        json={
            "transactions": [
                {
                    "transaction_id": "TX-DUP-BATCH-1",
                    "customer_id": "CUST-DUP-1",
                    "amount": 50.0,
                    "merchant_id": "MRC-RET-01",
                    "payment_method": "credit_card",
                    "device_info": "iPhone",
                    "location": "New York, US",
                    "ip_address": "198.51.10.1",
                },
                {
                    "transaction_id": "TX-DUP-BATCH-1",
                    "customer_id": "CUST-DUP-1",
                    "amount": 75.0,
                    "merchant_id": "MRC-RET-01",
                    "payment_method": "credit_card",
                    "device_info": "iPhone",
                    "location": "New York, US",
                    "ip_address": "198.51.10.1",
                },
            ]
        },
    )
    assert dup_batch.status_code == 422
    assert dup_batch.json()["error"] == "validation_error"


@pytest.mark.asyncio
async def test_rbac_enforcement_across_sensitive_endpoints(api_client) -> None:
    viewer_tok = await _login(api_client, "viewer@sentinelai.dev", "SentinelViewer!2026")
    analyst_tok = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    v_hdr = {"Authorization": f"Bearer {viewer_tok}"}
    a_hdr = {"Authorization": f"Bearer {analyst_tok}"}

    sample_tx = {
        "transaction_id": "TX-RBAC-CHECK-1",
        "customer_id": "CUST-RBAC-1",
        "amount": 40.0,
        "merchant_id": "MRC-RET-01",
        "payment_method": "credit_card",
        "device_info": "iPhone",
        "location": "New York, US",
        "ip_address": "198.51.10.1",
    }
    assert (await api_client.post("/api/v1/transactions/analyze", headers=v_hdr, json=sample_tx)).status_code == 403
    assert (await api_client.post("/api/v1/transactions/batch", headers=v_hdr, json={"transactions": [sample_tx]})).status_code == 403
    assert (await api_client.get("/api/v1/analytics/audit-logs", headers=v_hdr)).status_code == 403
    assert (
        await api_client.post(
            "/api/v1/models/monitoring/feedback",
            headers=v_hdr,
            json={"transaction_id": "TX-1", "actual_is_fraud": False},
        )
    ).status_code == 403

    # Viewer can read non-privileged analytics
    assert (await api_client.get("/api/v1/analytics/overview", headers=v_hdr)).status_code == 200

    # Analyst cannot promote or rollback models
    assert (
        await api_client.post(
            "/api/v1/models/1/promote",
            headers=a_hdr,
            json={"confirm_validation_passed": True},
        )
    ).status_code == 403
    assert (
        await api_client.post(
            "/api/v1/models/1/rollback",
            headers=a_hdr,
            json={"confirm_rollback": True, "reason": "Unauthorized attempt"},
        )
    ).status_code == 403


@pytest.mark.asyncio
async def test_performance_latency_and_concurrent_requests(api_client) -> None:
    cfg = MLConfig()
    if not cfg.bundle_path.exists():
        pytest.skip("Trained model bundle not available yet.")

    # 1. Measure direct ML inference latency (cold-start tracked separately from warm calls)
    engine = FraudInferenceEngine(cfg.bundle_path, cfg)
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    inf_latencies: list[float] = []
    for i in range(5):
        out = engine.predict_transaction(
            {
                "transaction_id": f"PERF-INF-{i}",
                "customer_id": "CUST-PERF-DIRECT",
                "amount": 55.0 + i * 5.0,
                "timestamp": now,
                "merchant_id": "MRC-GROC-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            }
        )
        inf_latencies.append(float(out["inference_latency_ms"]))
    assert inf_latencies[0] < 3000.0
    assert max(inf_latencies[1:]) < 1000.0

    # 2. Measure concurrent read + scoring requests cleanly with asyncio.gather
    analyst_tok = await _login(api_client, "analyst@sentinelai.dev", "SentinelAnalyst!2026")
    hdr = {"Authorization": f"Bearer {analyst_tok}"}

    t0 = time.perf_counter()
    read_tasks = [api_client.get("/api/v1/transactions?limit=20", headers=hdr) for _ in range(10)]
    read_resps = await asyncio.gather(*read_tasks)
    read_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert all(r.status_code == 200 for r in read_resps)
    assert read_elapsed_ms < 5000.0

    # Concurrent scoring on distinct transactions
    score_tasks = [
        api_client.post(
            "/api/v1/transactions/analyze",
            headers=hdr,
            json={
                "transaction_id": f"TX-CONC-{i}",
                "customer_id": f"CUST-CONC-{i}",
                "amount": 95.0 + i * 10.0,
                "timestamp": (now + timedelta(seconds=i)).isoformat(),
                "merchant_id": "MRC-RET-01",
                "payment_method": "credit_card",
                "device_info": "iPhone 15 Pro",
                "location": "New York, US",
                "ip_address": "198.51.10.22",
            },
        )
        for i in range(6)
    ]
    score_resps = await asyncio.gather(*score_tasks)
    assert all(r.status_code == 200 for r in score_resps)
