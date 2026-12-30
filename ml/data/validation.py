"""Dataset validation checks to enforce schema integrity and prevent silent corruption."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ml.data.schemas import (
    CREDIT_CARD_REQUIRED_COLUMNS,
    IEEE_CIS_REQUIRED_COLUMNS,
    OPERATIONAL_REQUIRED_COLUMNS,
)


@dataclass
class ValidationReport:
    """Structured result of validating a fraud detection dataset."""

    is_valid: bool
    dataset_type: str
    row_count: int
    column_count: int
    duplicate_rows: int
    missing_value_counts: dict[str, int]
    positive_class_count: int
    negative_class_count: int
    fraud_rate: float
    primary_key_duplicates: int = 0
    missing_value_percentages: dict[str, float] = field(default_factory=dict)
    infinite_value_counts: dict[str, int] = field(default_factory=dict)
    amount_outliers_iqr: int = 0
    memory_usage_mb: float = 0.0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "dataset_type": self.dataset_type,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "duplicate_rows": self.duplicate_rows,
            "primary_key_duplicates": self.primary_key_duplicates,
            "missing_value_counts": self.missing_value_counts,
            "missing_value_percentages": self.missing_value_percentages,
            "infinite_value_counts": self.infinite_value_counts,
            "amount_outliers_iqr": self.amount_outliers_iqr,
            "memory_usage_mb": self.memory_usage_mb,
            "positive_class_count": self.positive_class_count,
            "negative_class_count": self.negative_class_count,
            "fraud_rate": round(self.fraud_rate, 6),
            "errors": self.errors,
            "warnings": self.warnings,
        }


SCHEMA_SPECS: dict[str, tuple[tuple[str, ...], str, str | None, str | None]] = {
    "creditcard": (CREDIT_CARD_REQUIRED_COLUMNS, "Class", "Amount", None),
    "ieee_cis": (IEEE_CIS_REQUIRED_COLUMNS, "isFraud", "TransactionAmt", "TransactionID"),
    "operational": (OPERATIONAL_REQUIRED_COLUMNS, "is_fraud", "amount", "transaction_id"),
}


def validate_dataframe(df: pd.DataFrame, dataset_type: str) -> ValidationReport:
    """Validate schema, target distribution, nulls, duplicates, infinities, and domain constraints."""
    if dataset_type not in SCHEMA_SPECS:
        raise ValueError(
            f"Unsupported dataset_type '{dataset_type}'. Expected one of {list(SCHEMA_SPECS)}"
        )

    required_cols, target_col, amount_col, id_col = SCHEMA_SPECS[dataset_type]
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("Dataset is empty (0 rows).")

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    duplicate_rows = int(df.duplicated().sum()) if not df.empty else 0
    if duplicate_rows > 0:
        warnings.append(f"Detected {duplicate_rows} exact duplicate rows; cleaning will deduplicate.")

    pk_dups = 0
    if id_col and id_col in df.columns and not df.empty:
        pk_dups = int(df.duplicated(subset=[id_col]).sum())
        if pk_dups > 0:
            warnings.append(f"Detected {pk_dups} duplicate IDs in '{id_col}'.")

    total_rows = max(int(len(df)), 1)
    missing_counts = {
        str(col): int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0
    }
    missing_pcts = {
        col: round(cnt / total_rows * 100.0, 3) for col, cnt in missing_counts.items()
    }

    inf_counts: dict[str, int] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        cnt = int(np.isinf(df[col].to_numpy(dtype=np.float64, na_value=0.0)).sum())
        if cnt > 0:
            inf_counts[str(col)] = cnt
    if inf_counts:
        warnings.append(f"Infinite values detected in numeric columns: {list(inf_counts.keys())}")

    pos_count = 0
    neg_count = 0
    fraud_rate = 0.0

    if target_col in df.columns and not df.empty:
        target_series = df[target_col]
        if target_series.isna().any():
            errors.append(f"Target column '{target_col}' contains missing values.")
        unique_vals = set(target_series.dropna().unique().tolist())
        if not unique_vals.issubset({0, 1}):
            errors.append(f"Target column '{target_col}' must be binary {{0, 1}}, got {sorted(unique_vals)}")
        else:
            pos_count = int((target_series == 1).sum())
            neg_count = int((target_series == 0).sum())
            total = pos_count + neg_count
            fraud_rate = float(pos_count / total) if total > 0 else 0.0
            if pos_count < 10:
                errors.append(
                    f"Insufficient positive fraud samples ({pos_count}) for stratified CV."
                )
            elif fraud_rate < 0.005:
                warnings.append(
                    f"Severe class imbalance detected (fraud_rate={fraud_rate:.4%})."
                )

    outliers_iqr = 0
    if amount_col and amount_col in df.columns and not df.empty:
        amt_series = pd.to_numeric(df[amount_col], errors="coerce").dropna()
        if (amt_series < 0).any():
            errors.append(f"Amount column '{amount_col}' contains negative values.")
        if len(amt_series) >= 4:
            q1, q3 = np.quantile(amt_series, [0.25, 0.75])
            iqr = max(float(q3 - q1), 0.0)
            upper = q3 + 1.5 * iqr
            outliers_iqr = int((amt_series > upper).sum())

    if dataset_type == "operational" and "timestamp" in df.columns and not df.empty:
        parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        bad_ts = int(parsed_ts.isna().sum())
        if bad_ts > 0:
            errors.append(f"Found {bad_ts} unparseable timestamps in 'timestamp'.")

    mem_mb = round(float(df.memory_usage(deep=True).sum() / (1024 * 1024)), 3) if not df.empty else 0.0

    return ValidationReport(
        is_valid=len(errors) == 0,
        dataset_type=dataset_type,
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        duplicate_rows=duplicate_rows,
        primary_key_duplicates=pk_dups,
        missing_value_counts=missing_counts,
        missing_value_percentages=missing_pcts,
        infinite_value_counts=inf_counts,
        amount_outliers_iqr=outliers_iqr,
        memory_usage_mb=mem_mb,
        positive_class_count=pos_count,
        negative_class_count=neg_count,
        fraud_rate=fraud_rate,
        errors=errors,
        warnings=warnings,
    )
