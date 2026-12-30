"""Dataset cleaning and leakage-free train-fit imputer/cleaner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def clean_operational_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Perform deterministic structural cleaning before splitting.
    Does NOT compute dataset-wide statistics (no mean/median leakage).
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Deduplicate exact rows and duplicate transaction IDs (keep earliest occurrence)
    cleaned = cleaned.drop_duplicates()
    if "transaction_id" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first")

    if "timestamp" in cleaned.columns:
        cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce", utc=True)
        cleaned = cleaned.dropna(subset=["timestamp"])

    if "amount" in cleaned.columns:
        cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")
        cleaned = cleaned.dropna(subset=["amount"])
        cleaned = cleaned[cleaned["amount"] >= 0]

    for str_col in ("customer_id", "merchant_id", "payment_method", "device_info", "location", "ip_address"):
        if str_col in cleaned.columns:
            cleaned[str_col] = cleaned[str_col].where(cleaned[str_col].notna(), None)

    if "timestamp" in cleaned.columns:
        cleaned = cleaned.sort_values("timestamp").reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    summary = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(cleaned),
        "duplicates_or_invalid_removed": initial_rows - len(cleaned),
    }
    return cleaned, summary


def clean_public_dataframe(
    df: pd.DataFrame,
    target_col: str,
    time_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean public dataset (creditcard / IEEE-CIS) without computing global stats."""
    cleaned = df.copy()
    initial_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.dropna(subset=[target_col])
    cleaned[target_col] = cleaned[target_col].astype(int)

    if time_col and time_col in cleaned.columns:
        cleaned = cleaned.sort_values(time_col).reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    return cleaned, {
        "initial_rows": initial_rows,
        "cleaned_rows": len(cleaned),
        "duplicates_or_invalid_removed": initial_rows - len(cleaned),
    }


@dataclass
class LeakageFreeImputer:
    """Fits medians/modes strictly on training split and transforms validation/test/live."""

    numeric_cols: list[str]
    categorical_cols: list[str]
    numeric_medians_: dict[str, float] = field(default_factory=dict)
    categorical_modes_: dict[str, str] = field(default_factory=dict)
    is_fitted_: bool = False

    def fit(self, df: pd.DataFrame) -> "LeakageFreeImputer":
        self.numeric_medians_ = {}
        for col in self.numeric_cols:
            if col in df.columns:
                series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                med = float(series.median()) if series.notna().any() else 0.0
                self.numeric_medians_[col] = med

        self.categorical_modes_ = {}
        for col in self.categorical_cols:
            if col in df.columns:
                non_null = df[col].dropna().astype(str)
                self.categorical_modes_[col] = str(non_null.mode().iloc[0]) if not non_null.empty else "unknown"

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("LeakageFreeImputer must be fit on training data before transform.")
        out = df.copy()
        for col, med in self.numeric_medians_.items():
            if col in out.columns:
                out[col] = (
                    pd.to_numeric(out[col], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .fillna(med)
                )
            else:
                out[col] = med

        for col, mode_val in self.categorical_modes_.items():
            if col in out.columns:
                out[col] = out[col].fillna(mode_val).astype(str)
            else:
                out[col] = mode_val
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
