"""Phase 9 Integration Tests: PostgreSQL ORM/Repository CRUD, Pagination, Indexes, Redis & Error Handling."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.app.core.security import hash_password
from backend.app.database.redis_client import RedisService
from backend.app.database.repositories import (
    AuditLogRepository,
    CustomerRepository,
    FraudAlertRepository,
    ModelRepository,
    PredictionRepository,
    TransactionRepository,
    UserRepository,
)
from backend.app.database.session import Base, build_async_engine, get_db
from backend.app.main import app
from backend.app.models.entities import (
    AuditLog,
    Customer,
    FraudAlert,
    FraudPrediction,
    MLModel,
    ModelMetric,
    Transaction,
)


@pytest.mark.asyncio
async def test_repository_crud_pagination_and_all_eight_tables(tmp_path: Path) -> None:
    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'phase9_repo.db').as_posix()}"
    engine = build_async_engine(db_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        table_names = await conn.run_sync(lambda c: inspect(c).get_table_names())

    assert {
        "users",
        "customers",
        "transactions",
        "fraud_predictions",
        "fraud_alerts",
        "models",
        "model_metrics",
        "audit_logs",
    }.issubset(set(table_names))

    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as db:
        user_repo = UserRepository(db)
        u = await user_repo.create(
            email="repo.tester@sentinelai.dev",
            full_name="Repo Tester",
            hashed_password=hash_password("Pass12345!"),
            role="analyst",
        )
        assert (await user_repo.get_by_email("repo.tester@sentinelai.dev")).id == u.id
        await user_repo.update_role_and_active(u, role="admin")
        assert (await user_repo.get_by_id(u.id)).role == "admin"

        cust_repo = CustomerRepository(db)
        cust = Customer(
            customer_code="CUST-P9-01",
            home_country="US",
            tx_count=3,
            avg_amount=120.0,
            max_amount=240.0,
            std_amount=40.0,
            typical_hour_utc=14.0,
            common_devices=["iPhone 15"],
            common_locations=["New York, US"],
            common_ip_prefixes=["198.51"],
        )
        await cust_repo.create_or_update(cust)

        tx_repo = TransactionRepository(db)
        pred_repo = PredictionRepository(db)
        alert_repo = FraudAlertRepository(db)
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

        for i in range(5):
            tx = Transaction(
                transaction_id=f"TX-P9-{i}",
                customer_pk=cust.id,
                customer_code=cust.customer_code,
                amount=100.0 + i * 50.0,
                timestamp=t0 + timedelta(hours=i),
                merchant_id="MRC-RET-01",
                merchant_category="retail",
                payment_method="credit_card",
                device_info="iPhone 15",
                device_type="mobile",
                location="New York, US",
                ip_address="198.51.10.1",
                status="completed",
                is_synthetic_demo=True,
                engineered_features={"amount": 100.0 + i * 50.0},
            )
            await tx_repo.create(tx)
            pred = FraudPrediction(
                transaction_pk=tx.id,
                transaction_id=tx.transaction_id,
                model_name="Random Forest",
                model_version="v1",
                fraud_probability=0.85 if i >= 3 else 0.05,
                is_probability_calibrated=True,
                calibration_method="isotonic",
                anomaly_score=0.80 if i >= 3 else 0.10,
                risk_score=84 if i >= 3 else 6,
                risk_category="High Risk" if i >= 3 else "Low Risk",
                is_fraud_predicted=i >= 3,
                decision_threshold=0.5,
                prediction_confidence=0.92,
                risk_factors=["Unusual amount"] if i >= 3 else [],
                shap_explanation={"base_value": 0.5},
                behavioural_analysis={"behavioural_analysis_available": True},
                explanation_summary="Test summary",
            )
            await pred_repo.create(pred)
            if i >= 3:
                await alert_repo.create(
                    FraudAlert(
                        transaction_pk=tx.id,
                        prediction_pk=pred.id,
                        transaction_id=tx.transaction_id,
                        customer_code=cust.customer_code,
                        risk_score=pred.risk_score,
                        risk_category=pred.risk_category,
                        status="open",
                        requires_human_approval=True,
                    )
                )

        # Pagination verification
        page1 = await tx_repo.list_paginated(limit=2, offset=0)
        page2 = await tx_repo.list_paginated(limit=2, offset=2)
        page3 = await tx_repo.list_paginated(limit=2, offset=4)
        assert page1.total == 5
        assert page1.has_next is True and page1.has_prev is False
        assert page2.has_next is True and page2.has_prev is True
        assert page3.has_next is False and len(page3.items) == 1

        alert_page = await alert_repo.list_paginated(status="open", limit=10, offset=0)
        assert alert_page.total == 2
        first_alert = alert_page.items[0][0]
        await alert_repo.update_decision(
            first_alert, new_status="simulated_blocked", reviewer_user_id=u.id, notes="Verified"
        )
        assert (await alert_repo.get_by_id(first_alert.id)).status == "simulated_blocked"

        model_repo = ModelRepository(db)
        m_row = MLModel(
            model_name="XGBoost",
            model_version="v-test",
            algorithm="XGBClassifier",
            model_family="supervised",
            imbalance_strategy="scale_pos_weight",
            dataset_name="synthetic_demo",
            is_synthetic_data=True,
            is_calibrated=True,
            decision_threshold=0.5,
            approval_status="evaluated",
        )
        await model_repo.create_with_metrics(
            m_row,
            [
                ModelMetric(
                    split_name="test",
                    precision=0.95,
                    recall=0.94,
                    f1_score=0.945,
                    roc_auc=0.99,
                    pr_auc=0.98,
                    false_positive_rate=0.002,
                    confusion_matrix={"tn": 100, "fp": 1, "fn": 1, "tp": 15},
                    curves={},
                )
            ],
        )
        assert len(await model_repo.list_with_metrics()) == 1

        audit_repo = AuditLogRepository(db)
        await audit_repo.create(
            AuditLog(
                user_id=u.id,
                actor_email=u.email,
                actor_role=u.role,
                action="TEST_AUDIT",
                resource_type="transaction",
                resource_id="TX-P9-0",
                details={"ok": True},
            )
        )
        aud_page = await audit_repo.list_paginated(action="TEST_AUDIT")
        assert aud_page.total == 1

        # Delete user cleanly (verifies CRUD delete)
        await user_repo.delete(u)
        assert await user_repo.get_by_id(u.id) is None
        await db.commit()

    await engine.dispose()


@pytest.mark.asyncio
async def test_redis_caching_ttl_expiration_state_and_invalidation() -> None:
    svc = RedisService(redis_url="redis://127.0.0.1:6399/0")  # uses local in-memory fallback cleanly
    await svc.set_json("customer:profile:CUST-R1", {"avg_amount": 75.0}, ttl_seconds=60)
    await svc.set_json("analytics:overview", {"total_transactions": 10}, ttl_seconds=60)
    await svc.set_json("models:performance", {"models": []}, ttl_seconds=60)

    assert (await svc.get_json("customer:profile:CUST-R1"))["avg_amount"] == 75.0
    await svc.invalidate_customer_cache("CUST-R1")
    assert await svc.get_json("customer:profile:CUST-R1") is None
    assert await svc.get_json("analytics:overview") is None

    await svc.invalidate_model_cache()
    assert await svc.get_json("models:performance") is None

    # Temporary tx state capping & TTL expiry
    for i in range(55):
        state = await svc.append_tx_state("CUST-R1", {"transaction_id": f"T{i}", "amount": 10.0 + i})
    assert len(state) == 50

    await svc.set_json("short:ttl", {"x": 1}, ttl_seconds=1)
    await asyncio.sleep(1.15)
    assert await svc.get_json("short:ttl") is None

    allowed_1, rem_1 = await svc.check_rate_limit("client:1", max_requests=2, window_seconds=60)
    allowed_2, rem_2 = await svc.check_rate_limit("client:1", max_requests=2, window_seconds=60)
    allowed_3, rem_3 = await svc.check_rate_limit("client:1", max_requests=2, window_seconds=60)
    assert allowed_1 is True and rem_1 == 1
    assert allowed_2 is True and rem_2 == 0
    assert allowed_3 is False and rem_3 == 0


@pytest.mark.asyncio
async def test_graceful_database_failure_returns_503(api_client) -> None:
    token = (
        await api_client.post(
            "/api/v1/auth/login",
            json={"email": "admin@sentinelai.dev", "password": "SentinelAdmin!2026"},
        )
    ).json()["access_token"]

    class BrokenSession:
        async def execute(self, *args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("simulated connection drop"))

    async def _broken_db():
        yield BrokenSession()

    app.dependency_overrides[get_db] = _broken_db
    try:
        resp = await api_client.get(
            "/api/v1/transactions",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 503
        assert resp.json()["error"] == "database_unavailable"
    finally:
        app.dependency_overrides.pop(get_db, None)
