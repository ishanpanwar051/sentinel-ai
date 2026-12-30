"""
Reusable transaction, time-based, amount-based, and frequency-based feature engineering
for Credit Card Fraud, IEEE-CIS, and Operational datasets with strict train-only fitting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ml.features.behavioural import extract_causal_behavioural_features


def add_transaction_time_and_amount_features(
    df: pd.DataFrame,
    dataset_type: str,
) -> pd.DataFrame:
    """
    Create deterministic row-level transaction, time-based, and amount-based features
    without computing any global cross-row statistics (zero data leakage).
    """
    out = df.copy()

    if dataset_type == "creditcard":
        time_sec = pd.to_numeric(out["Time"], errors="coerce").fillna(0.0)
        amt = pd.to_numeric(out["Amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
        hour_mod = (time_sec // 3600.0) % 24.0
        angle = 2.0 * np.pi * (hour_mod / 24.0)

        out["tx_amount_log"] = np.log1p(amt)
        out["tx_amount_cents"] = np.round((amt - np.floor(amt)) * 100.0, 2)
        out["is_round_amount"] = (np.isclose(amt % 1.0, 0.0) & (amt > 0)).astype(int)
        out["is_micro_amount"] = (amt <= 5.0).astype(int)
        out["hour_of_day"] = hour_mod.astype(int)
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        out["is_night_tx"] = ((hour_mod <= 5) | (hour_mod >= 23)).astype(int)
        out["day_index"] = (time_sec // 86400.0).astype(int)

        # PCA magnitude signal (L2 norm across V1..V28 available in public CreditCard schema)
        v_cols = [f"V{i}" for i in range(1, 29) if f"V{i}" in out.columns]
        if v_cols:
            v_arr = out[v_cols].fillna(0.0).to_numpy(dtype=np.float64)
            out["pca_l2_norm"] = np.sqrt(np.sum(v_arr * v_arr, axis=1))
        return out

    if dataset_type == "ieee_cis":
        dt_sec = pd.to_numeric(out["TransactionDT"], errors="coerce").fillna(0.0)
        amt = pd.to_numeric(out["TransactionAmt"], errors="coerce").fillna(0.0).clip(lower=0.0)
        hour_mod = (dt_sec // 3600.0) % 24.0
        day_idx = (dt_sec // 86400.0).astype(int)
        angle = 2.0 * np.pi * (hour_mod / 24.0)

        out["tx_amount_log"] = np.log1p(amt)
        out["tx_amount_cents"] = np.round((amt - np.floor(amt)) * 100.0, 2)
        out["is_round_amount"] = (np.isclose(amt % 1.0, 0.0) & (amt > 0)).astype(int)
        out["is_micro_amount"] = (amt <= 5.0).astype(int)
        out["hour_of_day"] = hour_mod.astype(int)
        out["day_of_week"] = (day_idx % 7).astype(int)
        out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
        out["is_night_tx"] = ((hour_mod <= 5) | (hour_mod >= 23)).astype(int)
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        if "P_emaildomain" in out.columns and "R_emaildomain" in out.columns:
            p_dom = out["P_emaildomain"].fillna("MISSING").astype(str)
            r_dom = out["R_emaildomain"].fillna("MISSING").astype(str)
            out["email_domain_match"] = ((p_dom != "MISSING") & (p_dom == r_dom)).astype(int)
        if "DeviceInfo" in out.columns:
            out["has_device_info"] = out["DeviceInfo"].notna().astype(int)
        return out

    if dataset_type == "operational":
        feat_df = extract_causal_behavioural_features(out)
        amt = pd.to_numeric(feat_df["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
        feat_df["is_round_amount"] = (np.isclose(amt % 1.0, 0.0) & (amt > 0)).astype(int)
        feat_df["is_micro_amount"] = (amt <= 5.0).astype(int)
        return feat_df

    raise ValueError(f"Unsupported dataset_type '{dataset_type}'.")


class TrainFitGroupAndFrequencyEncoder(BaseEstimator, TransformerMixin):
    """
    Leakage-free train-only encoder adding:
    1. Frequency-based features (e.g., card1_freq, P_emaildomain_freq, ProductCD_freq)
    2. Train-fit group amount ratios (e.g., TransactionAmt / mean(TransactionAmt | ProductCD))
    """

    def __init__(
        self,
        freq_columns: list[str] | None = None,
        group_col: str | None = None,
        amount_col: str | None = None,
    ) -> None:
        self.freq_columns = freq_columns or []
        self.group_col = group_col
        self.amount_col = amount_col
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.group_amt_means_: dict[str, float] = {}
        self.global_amt_mean_: float = 1.0
        self.global_amt_std_: float = 1.0

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TrainFitGroupAndFrequencyEncoder":
        self.freq_maps_ = {}
        n = max(len(X), 1)
        for col in self.freq_columns:
            if col in X.columns:
                counts = X[col].fillna("MISSING").astype(str).value_counts(dropna=False)
                self.freq_maps_[col] = {str(k): float(v / n) for k, v in counts.items()}

        self.group_amt_means_ = {}
        if self.amount_col and self.amount_col in X.columns:
            amt = pd.to_numeric(X[self.amount_col], errors="coerce").dropna()
            self.global_amt_mean_ = float(amt.mean()) if not amt.empty else 1.0
            self.global_amt_std_ = float(amt.std()) if len(amt) > 1 and amt.std() > 0 else 1.0
            if self.group_col and self.group_col in X.columns:
                grp = (
                    pd.DataFrame(
                        {
                            "g": X[self.group_col].fillna("MISSING").astype(str),
                            "a": pd.to_numeric(X[self.amount_col], errors="coerce"),
                        }
                    )
                    .dropna()
                    .groupby("g")["a"]
                    .mean()
                )
                self.group_amt_means_ = {str(k): float(v) for k, v in grp.items()}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col, fmap in self.freq_maps_.items():
            if col in out.columns:
                keys = out[col].fillna("MISSING").astype(str)
                out[f"{col}_freq"] = keys.map(fmap).fillna(0.0).astype(np.float64)

        if self.amount_col and self.amount_col in out.columns:
            amt = pd.to_numeric(out[self.amount_col], errors="coerce").fillna(self.global_amt_mean_)
            out[f"{self.amount_col}_zscore_train"] = (amt - self.global_amt_mean_) / max(
                self.global_amt_std_, 1e-6
            )
            if self.group_col and self.group_col in out.columns and self.group_amt_means_:
                grp_means = (
                    out[self.group_col]
                    .fillna("MISSING")
                    .astype(str)
                    .map(self.group_amt_means_)
                    .fillna(self.global_amt_mean_)
                )
                out[f"{self.amount_col}_vs_{self.group_col}_ratio"] = amt / np.maximum(grp_means, 1.0)
        return out
