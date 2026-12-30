"""
Single reusable validated PredictionService wrapping FraudInferenceEngine with
strict input validation, safe model loading, and causal batch prediction.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from ml.config import MLConfig
from ml.features.behavioural import (
    CustomerHistoryState,
    build_state_from_history,
    infer_merchant_category,
)
from ml.inference.risk_engine import FraudInferenceEngine, ModelLoadError


class TransactionValidationError(ValueError):
    """Raised when an incoming transaction fails domain/schema validation."""


class ValidatedPreviousTransaction(BaseModel):
    timestamp: datetime
    amount: float = Field(gt=0.0, le=10_000_000.0)
    device_info: str | None = None
    location: str | None = None
    ip_address: str | None = None
    tx_status: Literal["completed", "failed"] = "completed"


class ValidatedTransactionInput(BaseModel):
    transaction_id: str = Field(min_length=2, max_length=64)
    customer_id: str = Field(min_length=2, max_length=64)
    amount: float = Field(gt=0.0, le=10_000_000.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    merchant_id: str = Field(min_length=2, max_length=64)
    merchant_category: str | None = None
    payment_method: Literal[
        "credit_card",
        "debit_card",
        "digital_wallet",
        "wire_transfer",
        "crypto_gateway",
    ]
    device_info: str = Field(min_length=2, max_length=255)
    device_type: str | None = None
    location: str = Field(min_length=2, max_length=120)
    ip_address: str = Field(min_length=3, max_length=64)
    failed_attempts_last_24h: int = Field(default=0, ge=0, le=100)
    tx_status: Literal["completed", "failed"] = "completed"
    previous_transactions: list[ValidatedPreviousTransaction] = Field(default_factory=list)


class PredictionService:
    """Reusable application-agnostic fraud prediction service with input validation & error handling."""

    def __init__(
        self,
        bundle_path: Path | None = None,
        config: MLConfig | None = None,
        default_threshold_override: float | None = None,
    ) -> None:
        self.config = config or MLConfig()
        self.engine = FraudInferenceEngine(bundle_path=bundle_path, config=self.config)
        self.default_threshold_override = default_threshold_override

    def ensure_ready(self) -> dict[str, Any]:
        """Verify model bundle loads cleanly and return model metadata."""
        return self.engine.get_model_metadata()

    def validate_transaction(self, payload: dict[str, Any] | ValidatedTransactionInput) -> ValidatedTransactionInput:
        if isinstance(payload, ValidatedTransactionInput):
            return payload
        try:
            return ValidatedTransactionInput(**payload)
        except ValidationError as exc:
            raise TransactionValidationError(f"Invalid transaction input: {exc}") from exc

    def predict(
        self,
        transaction: dict[str, Any] | ValidatedTransactionInput,
        customer_history: list[dict[str, Any]] | None = None,
        decision_threshold_override: float | None = None,
    ) -> dict[str, Any]:
        """Validate transaction features, load model safely, and return structured prediction."""
        validated = self.validate_transaction(transaction)
        tx_dict = validated.model_dump()

        history_records = list(customer_history or [])
        if validated.previous_transactions:
            history_records.extend(item.model_dump() for item in validated.previous_transactions)

        eff_thr = (
            decision_threshold_override
            if decision_threshold_override is not None
            else self.default_threshold_override
        )
        return self.engine.predict_transaction(
            transaction=tx_dict,
            customer_history=history_records or None,
            decision_threshold_override=eff_thr,
        )

    def predict_batch(
        self,
        transactions: list[dict[str, Any] | ValidatedTransactionInput],
        initial_histories: dict[str, list[dict[str, Any]]] | None = None,
        decision_threshold_override: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Score a batch chronologically per customer, updating causal history states
        strictly AFTER each transaction is scored.
        """
        validated_list = [self.validate_transaction(tx) for tx in transactions]
        ordered = sorted(validated_list, key=lambda t: t.timestamp)

        states: dict[str, CustomerHistoryState] = {}
        for cid, hist in (initial_histories or {}).items():
            if hist:
                states[cid] = build_state_from_history(hist)

        eff_thr = (
            decision_threshold_override
            if decision_threshold_override is not None
            else self.default_threshold_override
        )

        results: list[dict[str, Any]] = []
        for tx_obj in ordered:
            cid = tx_obj.customer_id
            state = states.get(cid)
            if state is None and tx_obj.previous_transactions:
                state = build_state_from_history(
                    [p.model_dump() for p in tx_obj.previous_transactions]
                )
            tx_dict = tx_obj.model_dump()
            res = self.engine.predict_transaction(
                transaction=tx_dict,
                history_state=state,
                decision_threshold_override=eff_thr,
            )
            results.append(res)

            # Update causal state for subsequent batch items belonging to the same customer
            if state is None:
                state = CustomerHistoryState()
                states[cid] = state
            state.update(
                timestamp=tx_obj.timestamp,
                amount=float(tx_obj.amount),
                device_info=tx_obj.device_info,
                location=tx_obj.location,
                ip_address=tx_obj.ip_address,
                tx_status=tx_obj.tx_status,
                merchant_category=infer_merchant_category(
                    tx_obj.merchant_id, tx_obj.merchant_category
                ),
                payment_method=tx_obj.payment_method,
            )
        return results


__all__ = [
    "ModelLoadError",
    "PredictionService",
    "TransactionValidationError",
    "ValidatedTransactionInput",
]
