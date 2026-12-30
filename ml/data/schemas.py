"""Dataset schemas and explicit feature provenance descriptors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

FeatureOrigin = Literal["public_dataset", "simulated_demo", "derived_behavioural"]


@dataclass(frozen=True)
class DatasetMetadata:
    """Explicitly documents dataset origin, truthfulness, and available schema."""

    dataset_name: str
    dataset_source: str
    is_synthetic: bool
    target_column: str
    timestamp_column: str | None
    id_column: str | None
    actual_columns: list[str]
    unavailable_operational_fields: list[str]
    feature_provenance: dict[str, FeatureOrigin] = field(default_factory=dict)
    notes: str = ""


CREDIT_CARD_REQUIRED_COLUMNS: tuple[str, ...] = (
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
    "Class",
)

IEEE_CIS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
)

OPERATIONAL_REQUIRED_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "customer_id",
    "amount",
    "timestamp",
    "merchant_id",
    "payment_method",
    "device_info",
    "location",
    "ip_address",
    "is_fraud",
)
