"""PostgreSQL database schema containing the 8 core SentinelAI tables."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """Platform operator / analyst / viewer accounts with RBAC roles."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="analyst")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class Customer(Base):
    """Aggregated customer behavioural profile updated causally from processed history."""

    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    home_country: Mapped[str | None] = mapped_column(String(16), nullable=True)
    tx_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_amount: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    max_amount: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    std_amount: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    typical_hour_utc: Mapped[float | None] = mapped_column(Float, nullable=True)
    common_devices: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    common_locations: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    common_ip_prefixes: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    last_transaction_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    transactions: Mapped[list["Transaction"]] = relationship(back_populates="customer")


class Transaction(Base):
    """Financial transaction records (simulated / analyzed)."""

    __tablename__ = "transactions"
    __table_args__ = (
        Index("ix_transactions_customer_ts", "customer_code", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    customer_pk: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("customers.id", ondelete="SET NULL"), nullable=True
    )
    customer_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    merchant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    merchant_category: Mapped[str] = mapped_column(String(64), nullable=False, default="retail")
    payment_method: Mapped[str] = mapped_column(String(48), nullable=False)
    device_info: Mapped[str | None] = mapped_column(String(255), nullable=True)
    device_type: Mapped[str] = mapped_column(String(48), nullable=False, default="unknown")
    location: Mapped[str | None] = mapped_column(String(120), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    is_synthetic_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    actual_is_fraud: Mapped[bool | None] = mapped_column(Boolean, nullable=True, index=True)
    labeled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    label_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    engineered_features: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    customer: Mapped["Customer | None"] = relationship(back_populates="transactions")
    prediction: Mapped["FraudPrediction | None"] = relationship(
        back_populates="transaction", uselist=False
    )
    alerts: Mapped[list["FraudAlert"]] = relationship(back_populates="transaction")


class FraudPrediction(Base):
    """Calibrated ML predictions, risk scores, SHAP attributions, and behavioural findings."""

    __tablename__ = "fraud_predictions"
    __table_args__ = (
        Index("ix_fraud_predictions_created", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_pk: Mapped[int] = mapped_column(
        Integer, ForeignKey("transactions.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    transaction_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    is_probability_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    calibration_method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    risk_category: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    is_fraud_predicted: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    prediction_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    risk_factors: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    shap_explanation: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    behavioural_analysis: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    explanation_summary: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    transaction: Mapped["Transaction"] = relationship(back_populates="prediction")


class FraudAlert(Base):
    """Medium/High risk fraud alerts requiring explicit human analyst/admin approval to block."""

    __tablename__ = "fraud_alerts"
    __table_args__ = (
        Index("ix_fraud_alerts_status_created", "status", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_pk: Mapped[int] = mapped_column(
        Integer, ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    prediction_pk: Mapped[int] = mapped_column(
        Integer, ForeignKey("fraud_predictions.id", ondelete="CASCADE"), nullable=False
    )
    transaction_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    customer_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    risk_score: Mapped[int] = mapped_column(Integer, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(24), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="open", index=True)
    requires_human_approval: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    reviewed_by_user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    review_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    transaction: Mapped["Transaction"] = relationship(back_populates="alerts")


class MLModel(Base):
    """Registered ML models and governance approval states."""

    __tablename__ = "models"
    __table_args__ = (
        Index("ix_models_approval_created", "approval_status", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    model_family: Mapped[str] = mapped_column(String(32), nullable=False)
    imbalance_strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False)
    is_synthetic_data: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    calibration_method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    approval_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="evaluated"
    )  # evaluated | pending_approval | approved_active | archived
    approved_by_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    metrics: Mapped[list["ModelMetric"]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )


class ModelMetric(Base):
    """Evaluation metrics recorded per model and dataset split."""

    __tablename__ = "model_metrics"
    __table_args__ = (
        Index("ix_model_metrics_model_split", "model_id", "split_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True
    )
    split_name: Mapped[str] = mapped_column(String(32), nullable=False, default="test")
    precision: Mapped[float] = mapped_column(Float, nullable=False)
    recall: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc: Mapped[float] = mapped_column(Float, nullable=False)
    pr_auc: Mapped[float] = mapped_column(Float, nullable=False)
    false_positive_rate: Mapped[float] = mapped_column(Float, nullable=False)
    brier_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ece: Mapped[float | None] = mapped_column(Float, nullable=True)
    cv_pr_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    confusion_matrix: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    curves: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    model: Mapped["MLModel"] = relationship(back_populates="metrics")


class AuditLog(Base):
    """Immutable audit log of security, alert, simulation, and model governance actions."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_actor_action", "actor_email", "action"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    actor_email: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    actor_role: Mapped[str] = mapped_column(String(32), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
