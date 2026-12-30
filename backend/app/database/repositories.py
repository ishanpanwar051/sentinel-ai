"""
Async SQLAlchemy Repository Layer providing clean CRUD, pagination, and relational queries
across all 8 SentinelAI PostgreSQL tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Generic, TypeVar

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.models.entities import (
    AuditLog,
    Customer,
    FraudAlert,
    FraudPrediction,
    MLModel,
    ModelMetric,
    Transaction,
    User,
)

T = TypeVar("T")


@dataclass
class PaginatedResult(Generic[T]):
    """Consistent pagination envelope returned by repository list queries."""

    items: list[T]
    total: int
    limit: int
    offset: int

    @property
    def has_next(self) -> bool:
        return (self.offset + len(self.items)) < self.total

    @property
    def has_prev(self) -> bool:
        return self.offset > 0


class UserRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(
        self,
        *,
        email: str,
        full_name: str,
        hashed_password: str,
        role: str = "viewer",
        is_active: bool = True,
    ) -> User:
        user = User(
            email=email.lower().strip(),
            full_name=full_name.strip(),
            hashed_password=hashed_password,
            role=role,
            is_active=is_active,
        )
        self.db.add(user)
        await self.db.flush()
        return user

    async def get_by_id(self, user_id: int) -> User | None:
        return (await self.db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()

    async def get_by_email(self, email: str) -> User | None:
        return (
            await self.db.execute(select(User).where(User.email == email.lower().strip()))
        ).scalar_one_or_none()

    async def update_role_and_active(
        self, user: User, *, role: str | None = None, is_active: bool | None = None
    ) -> User:
        if role is not None:
            user.role = role
        if is_active is not None:
            user.is_active = is_active
        await self.db.flush()
        return user

    async def delete(self, user: User) -> None:
        await self.db.delete(user)
        await self.db.flush()


class CustomerRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get_by_code(self, customer_code: str) -> Customer | None:
        return (
            await self.db.execute(
                select(Customer).where(Customer.customer_code == customer_code)
            )
        ).scalar_one_or_none()

    async def create_or_update(self, customer: Customer) -> Customer:
        self.db.add(customer)
        await self.db.flush()
        return customer

    async def list_paginated(self, *, limit: int = 50, offset: int = 0) -> PaginatedResult[Customer]:
        total = int((await self.db.execute(select(func.count(Customer.id)))).scalar_one())
        rows = (
            (
                await self.db.execute(
                    select(Customer)
                    .order_by(desc(Customer.tx_count), Customer.id)
                    .offset(offset)
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
        return PaginatedResult(items=list(rows), total=total, limit=limit, offset=offset)


class TransactionRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, tx: Transaction) -> Transaction:
        self.db.add(tx)
        await self.db.flush()
        return tx

    async def get_by_transaction_id(self, transaction_id: str) -> Transaction | None:
        stmt = (
            select(Transaction)
            .options(selectinload(Transaction.prediction), selectinload(Transaction.alerts))
            .where(Transaction.transaction_id == transaction_id)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_prior_for_customer(
        self, customer_code: str, before_ts: datetime, limit: int = 200
    ) -> list[Transaction]:
        stmt = (
            select(Transaction)
            .where(
                Transaction.customer_code == customer_code,
                Transaction.timestamp < before_ts,
            )
            .order_by(desc(Transaction.timestamp))
            .limit(limit)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_paginated(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        customer_id: str | None = None,
        risk_category: str | None = None,
        is_fraud_predicted: bool | None = None,
    ) -> PaginatedResult[Transaction]:
        base = (
            select(Transaction)
            .options(selectinload(Transaction.prediction))
            .outerjoin(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
        )
        cnt_q = (
            select(func.count(Transaction.id))
            .select_from(Transaction)
            .outerjoin(FraudPrediction, FraudPrediction.transaction_pk == Transaction.id)
        )

        if customer_id:
            base = base.where(Transaction.customer_code == customer_id)
            cnt_q = cnt_q.where(Transaction.customer_code == customer_id)
        if risk_category:
            base = base.where(FraudPrediction.risk_category == risk_category)
            cnt_q = cnt_q.where(FraudPrediction.risk_category == risk_category)
        if is_fraud_predicted is not None:
            base = base.where(FraudPrediction.is_fraud_predicted == is_fraud_predicted)
            cnt_q = cnt_q.where(FraudPrediction.is_fraud_predicted == is_fraud_predicted)

        total = int((await self.db.execute(cnt_q)).scalar_one())
        rows = (
            (
                await self.db.execute(
                    base.order_by(desc(Transaction.timestamp)).offset(offset).limit(limit)
                )
            )
            .scalars()
            .all()
        )
        return PaginatedResult(items=list(rows), total=total, limit=limit, offset=offset)


class PredictionRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, prediction: FraudPrediction) -> FraudPrediction:
        self.db.add(prediction)
        await self.db.flush()
        return prediction

    async def get_by_transaction_id(self, transaction_id: str) -> FraudPrediction | None:
        return (
            await self.db.execute(
                select(FraudPrediction).where(FraudPrediction.transaction_id == transaction_id)
            )
        ).scalar_one_or_none()


class FraudAlertRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, alert: FraudAlert) -> FraudAlert:
        self.db.add(alert)
        await self.db.flush()
        return alert

    async def get_by_id(self, alert_id: int) -> FraudAlert | None:
        return (
            await self.db.execute(select(FraudAlert).where(FraudAlert.id == alert_id))
        ).scalar_one_or_none()

    async def list_paginated(
        self,
        *,
        status: str | None = None,
        risk_category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> PaginatedResult[tuple[FraudAlert, Transaction, FraudPrediction]]:
        stmt = (
            select(FraudAlert, Transaction, FraudPrediction)
            .join(Transaction, Transaction.id == FraudAlert.transaction_pk)
            .join(FraudPrediction, FraudPrediction.id == FraudAlert.prediction_pk)
        )
        cnt_q = select(func.count(FraudAlert.id)).select_from(FraudAlert)
        if status:
            stmt = stmt.where(FraudAlert.status == status)
            cnt_q = cnt_q.where(FraudAlert.status == status)
        if risk_category:
            stmt = stmt.where(FraudAlert.risk_category == risk_category)
            cnt_q = cnt_q.where(FraudAlert.risk_category == risk_category)

        total = int((await self.db.execute(cnt_q)).scalar_one())
        rows = (
            await self.db.execute(
                stmt.order_by(desc(FraudAlert.created_at)).offset(offset).limit(limit)
            )
        ).all()
        return PaginatedResult(
            items=[(a, t, p) for a, t, p in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def update_decision(
        self,
        alert: FraudAlert,
        *,
        new_status: str,
        reviewer_user_id: int,
        notes: str | None,
    ) -> FraudAlert:
        alert.status = new_status
        alert.reviewed_by_user_id = reviewer_user_id
        alert.review_notes = notes
        alert.reviewed_at = datetime.now(timezone.utc)
        await self.db.flush()
        return alert


class ModelRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create_with_metrics(
        self, model: MLModel, metrics: list[ModelMetric]
    ) -> MLModel:
        self.db.add(model)
        await self.db.flush()
        for m in metrics:
            m.model_id = model.id
            self.db.add(m)
        await self.db.flush()
        return model

    async def list_with_metrics(self) -> list[MLModel]:
        stmt = (
            select(MLModel)
            .options(selectinload(MLModel.metrics))
            .order_by(desc(MLModel.created_at), MLModel.id)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def get_by_id(self, model_id: int) -> MLModel | None:
        stmt = (
            select(MLModel).options(selectinload(MLModel.metrics)).where(MLModel.id == model_id)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()


class AuditLogRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, entry: AuditLog) -> AuditLog:
        self.db.add(entry)
        await self.db.flush()
        return entry

    async def list_paginated(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        actor_email: str | None = None,
        action: str | None = None,
    ) -> PaginatedResult[AuditLog]:
        stmt = select(AuditLog)
        cnt_q = select(func.count(AuditLog.id))
        if actor_email:
            stmt = stmt.where(AuditLog.actor_email == actor_email)
            cnt_q = cnt_q.where(AuditLog.actor_email == actor_email)
        if action:
            stmt = stmt.where(AuditLog.action == action)
            cnt_q = cnt_q.where(AuditLog.action == action)

        total = int((await self.db.execute(cnt_q)).scalar_one())
        rows = (
            (
                await self.db.execute(
                    stmt.order_by(desc(AuditLog.created_at)).offset(offset).limit(limit)
                )
            )
            .scalars()
            .all()
        )
        return PaginatedResult(items=list(rows), total=total, limit=limit, offset=offset)
