"""Validated Pydantic v2 request/response schemas for SentinelAI FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

from ml.inference.scoring import RISK_SCORE_DISCLAIMER


# ---------------------------------------------------------------------------
# Auth & Users
# ---------------------------------------------------------------------------
class UserRegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=72)
    role: Literal["admin", "analyst", "viewer"] = "viewer"

    @field_validator("password")
    @classmethod
    def _validate_bcrypt_byte_length(cls, v: str) -> str:
        if len(v.encode("utf-8")) > 72:
            raise ValueError("Password exceeds bcrypt's 72-byte maximum length.")
        return v


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    id: int
    email: EmailStr
    full_name: str
    role: str
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserResponse


def _normalize_ip_address(v: str) -> str:
    import ipaddress

    cleaned = v.strip()
    try:
        ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError("ip_address must be a valid IPv4 or IPv6 address (e.g., 198.51.10.22).") from exc
    return cleaned


# ---------------------------------------------------------------------------
# Transactions & Inference
# ---------------------------------------------------------------------------
class PreviousTransactionItem(BaseModel):
    timestamp: datetime
    amount: float = Field(gt=0, le=10_000_000)
    merchant_id: str | None = Field(default=None, max_length=64)
    merchant_category: str | None = Field(default=None, max_length=64)
    payment_method: str | None = Field(default=None, max_length=48)
    device_info: str | None = Field(default=None, max_length=255)
    location: str | None = Field(default=None, max_length=120)
    ip_address: str | None = Field(default=None, max_length=64)
    tx_status: Literal["completed", "failed"] = "completed"


class TransactionAnalyzeRequest(BaseModel):
    transaction_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    customer_id: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    amount: float = Field(gt=0, le=10_000_000)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    merchant_id: str = Field(min_length=2, max_length=64)
    merchant_category: str | None = Field(default=None, max_length=64)
    payment_method: Literal[
        "credit_card",
        "debit_card",
        "digital_wallet",
        "wire_transfer",
        "crypto_gateway",
    ]
    device_info: str = Field(min_length=2, max_length=255)
    device_type: str | None = Field(default=None, max_length=48)
    location: str = Field(min_length=2, max_length=120)
    ip_address: str = Field(min_length=3, max_length=64)
    failed_attempts_last_24h: int = Field(default=0, ge=0, le=100)
    previous_transactions: list[PreviousTransactionItem] = Field(default_factory=list)
    tx_status: Literal["completed", "failed"] = "completed"
    is_synthetic_demo: bool = True
    skip_shap: bool = False
    include_counterfactuals: bool = False

    @field_validator("ip_address")
    @classmethod
    def _validate_ip_shape(cls, v: str) -> str:
        return _normalize_ip_address(v)


class BehaviouralEvaluationRequest(BaseModel):
    transaction_id: str = Field(default="BEH-EVAL-PREVIEW", min_length=2, max_length=64)
    amount: float = Field(gt=0, le=10_000_000)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    merchant_id: str = Field(min_length=2, max_length=64)
    merchant_category: str | None = Field(default=None, max_length=64)
    payment_method: Literal[
        "credit_card",
        "debit_card",
        "digital_wallet",
        "wire_transfer",
        "crypto_gateway",
    ] = "credit_card"
    device_info: str = Field(min_length=2, max_length=255)
    device_type: str | None = Field(default=None, max_length=48)
    location: str = Field(min_length=2, max_length=120)
    ip_address: str = Field(min_length=3, max_length=64)
    failed_attempts_last_24h: int = Field(default=0, ge=0, le=100)
    previous_transactions: list[PreviousTransactionItem] = Field(default_factory=list)

    @field_validator("ip_address")
    @classmethod
    def _validate_ip_shape(cls, v: str) -> str:
        return _normalize_ip_address(v)


class TransactionBatchRequest(BaseModel):
    transactions: list[TransactionAnalyzeRequest] = Field(min_length=1, max_length=200)

    @field_validator("transactions")
    @classmethod
    def _validate_unique_transaction_ids(
        cls, items: list[TransactionAnalyzeRequest]
    ) -> list[TransactionAnalyzeRequest]:
        seen: set[str] = set()
        for item in items:
            if item.transaction_id in seen:
                raise ValueError(
                    f"Duplicate transaction_id '{item.transaction_id}' inside batch payload."
                )
            seen.add(item.transaction_id)
        return items


class SHAPContributionItem(BaseModel):
    feature: str
    label: str
    value: Any
    shap_value: float
    abs_shap: float
    direction: Literal["risk_increasing", "risk_decreasing"]


class SHAPExplanationResponse(BaseModel):
    base_value: float
    shap_sum: float
    attribution_space: str
    top_risk_factors: list[SHAPContributionItem]
    positive_contributions: list[SHAPContributionItem]
    negative_contributions: list[SHAPContributionItem]
    all_contributions: list[SHAPContributionItem] = Field(default_factory=list)
    risk_reason_labels: list[str]
    explanation_summary: str


class BehaviouralAnalysisResponse(BaseModel):
    behavioural_analysis_available: bool
    status: str
    history_status: str = "INSUFFICIENT_HISTORY"
    insufficient_history: bool = False
    baseline_reliable: bool = False
    message: str
    behavioural_risk_score: int = 0
    baseline: dict[str, Any]
    rolling_stats: dict[str, Any] = Field(default_factory=dict)
    spending_patterns: dict[str, Any] = Field(default_factory=dict)
    current_signals: dict[str, Any]
    risk_indicators: dict[str, Any] = Field(default_factory=dict)
    detected_deviations: list[str]
    extended_features: dict[str, Any] = Field(default_factory=dict)


class TransactionAnalysisResponse(BaseModel):
    transaction_id: str
    customer_id: str
    amount: float
    timestamp: datetime
    merchant_id: str
    payment_method: str
    device_info: str | None
    location: str | None
    ip_address: str | None
    status: str
    is_synthetic_demo: bool
    fraud_probability: float
    is_probability_calibrated: bool
    calibration_method: str | None
    anomaly_score: float
    risk_score: int = Field(ge=0, le=100)
    risk_category: Literal["Low Risk", "Medium Risk", "High Risk"]
    risk_tier_5: str | None = None
    policy_action: str | None = None
    risk_score_is_calibrated_probability: bool = False
    risk_score_note: str = RISK_SCORE_DISCLAIMER
    prediction_result: Literal["Fraud", "Suspicious", "Genuine"]
    is_fraud_predicted: bool
    decision_threshold: float
    prediction_confidence: float
    confidence_band: str | None = None
    recommended_action: str | None = None
    model_name: str
    model_version: str
    risk_factors: list[str]
    explanation_summary: str
    shap_explanation: SHAPExplanationResponse
    behavioural_analysis: BehaviouralAnalysisResponse
    model_disagreement: dict[str, Any] | None = None
    uncertainty: dict[str, Any] | None = None
    counterfactuals: dict[str, Any] | None = None
    alert_created: bool = False
    alert_id: int | None = None
    analyzed_at: datetime


class BatchAnalysisResponse(BaseModel):
    total_processed: int
    flagged_count: int
    results: list[TransactionAnalysisResponse]


class TransactionRecordSummary(BaseModel):
    transaction_id: str
    customer_id: str
    amount: float
    timestamp: datetime
    merchant_id: str
    merchant_category: str
    payment_method: str
    device_info: str | None
    location: str | None
    ip_address: str | None
    status: str
    is_synthetic_demo: bool
    fraud_probability: float | None = None
    risk_score: int | None = None
    risk_category: str | None = None
    is_fraud_predicted: bool | None = None
    prediction_confidence: float | None = None
    explanation_summary: str | None = None


class TransactionListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[TransactionRecordSummary]


# ---------------------------------------------------------------------------
# Fraud Alerts (Simulated Blocking Requiring Human Approval)
# ---------------------------------------------------------------------------
class FraudAlertItem(BaseModel):
    id: int
    transaction_id: str
    customer_id: str
    amount: float | None = None
    merchant_id: str | None = None
    location: str | None = None
    risk_score: int
    risk_category: str
    fraud_probability: float | None = None
    status: str
    requires_human_approval: bool
    risk_factors: list[str] = Field(default_factory=list)
    explanation_summary: str | None = None
    review_notes: str | None = None
    reviewed_at: datetime | None = None
    created_at: datetime


class FraudAlertListResponse(BaseModel):
    total: int
    items: list[FraudAlertItem]


class AlertDecisionRequest(BaseModel):
    decision: Literal["approved_genuine", "simulated_blocked", "escalated", "dismissed"]
    confirm_human_approval: bool = False
    notes: str | None = Field(default=None, max_length=500)


class AlertDecisionResponse(BaseModel):
    alert_id: int
    transaction_id: str
    previous_status: str
    new_status: str
    simulated_action_note: str
    reviewed_by: str
    reviewed_at: datetime


# ---------------------------------------------------------------------------
# Analytics, Customer Behaviour, Models, Health
# ---------------------------------------------------------------------------
class OverviewAnalyticsResponse(BaseModel):
    total_transactions: int
    fraudulent_transactions: int
    genuine_transactions: int
    fraud_amount: float
    genuine_amount: float
    fraud_detection_rate: float
    average_risk_score: float
    open_alerts_count: int
    simulated_blocked_count: int
    risk_distribution: dict[str, int]
    fraud_trends: list[dict[str, Any]]
    payment_method_breakdown: list[dict[str, Any]]
    data_is_empty: bool


class CustomerBehaviourResponse(BaseModel):
    customer_id: str
    behavioural_analysis_available: bool
    history_status: str = "INSUFFICIENT_HISTORY"
    insufficient_history: bool = False
    baseline_reliable: bool = False
    message: str
    tx_count: int
    avg_amount: float | None
    max_amount: float | None
    min_amount: float | None = None
    std_amount: float | None
    tx_frequency_per_day: float | None = None
    tx_frequency_per_week: float | None = None
    typical_hour_utc: float | None
    typical_hours_utc: list[int] = Field(default_factory=list)
    common_devices: list[str]
    common_locations: list[str]
    common_ip_prefixes: list[str]
    rolling_stats: dict[str, Any] = Field(default_factory=dict)
    spending_patterns: dict[str, Any] = Field(default_factory=dict)
    risk_trend: list[dict[str, Any]] = Field(default_factory=list)
    last_transaction_at: datetime | None
    recent_transactions: list[TransactionRecordSummary]


class ModelPerformanceResponse(BaseModel):
    active_model: dict[str, Any] | None
    models: list[dict[str, Any]]
    smote_cv_benchmark: dict[str, Any]
    dataset_metadata: dict[str, Any]
    global_shap_importance: list[dict[str, Any]]
    eda_summary: dict[str, Any]


class ModelPromotionRequest(BaseModel):
    confirm_validation_passed: bool = False
    notes: str | None = Field(default=None, max_length=400)


class ModelRollbackRequest(BaseModel):
    confirm_rollback: bool = False
    reason: str = Field(min_length=5, max_length=400)


class ModelApprovalSubmitRequest(BaseModel):
    notes: str | None = Field(default=None, max_length=400)


class GroundTruthFeedbackRequest(BaseModel):
    transaction_id: str = Field(min_length=3, max_length=64)
    actual_is_fraud: bool
    label_source: str = Field(default="chargeback_confirmed", min_length=2, max_length=64)
    notes: str | None = Field(default=None, max_length=400)


class GroundTruthBatchFeedbackRequest(BaseModel):
    labels: list[GroundTruthFeedbackRequest] = Field(min_length=1, max_length=500)


class RiskPolicyUpdateRequest(BaseModel):
    very_low_max: int = Field(ge=0, le=96)
    low_max: int = Field(ge=1, le=97)
    medium_max: int = Field(ge=2, le=98)
    high_max: int = Field(ge=3, le=99)
    currency_symbol: Literal["USD", "INR"] = "USD"
    human_approval_required_for_block: bool = True


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    app_name: str
    version: str
    environment: str
    demo_mode: bool
    database: dict[str, Any]
    redis: dict[str, Any]
    ml_engine: dict[str, Any]
    mlflow: dict[str, Any]
    timestamp: datetime
