"""Train-only fitted outlier detection, diagnostic flagging, and safe clipping."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def detect_iqr_bounds(series: pd.Series, factor: float = 1.5) -> tuple[float, float]:
    """Compute IQR lower and upper bounds on a clean numeric series."""
    vals = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return -np.inf, np.inf
    q1, q3 = np.quantile(vals, [0.25, 0.75])
    iqr = max(float(q3 - q1), 0.0)
    return float(q1 - factor * iqr), float(q3 + factor * iqr)


class TrainFitOutlierHandler(BaseEstimator, TransformerMixin):
    """
    Fits IQR / quantile outlier bounds strictly on training data.
    Adds explicit outlier indicator flags (preserving fraud tail signals) and optionally
    winsorizes extreme upper artifacts at the train-fit upper quantile fence.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        iqr_factor: float = 3.0,
        clip_quantile: float | None = 0.999,
        add_flags: bool = True,
    ) -> None:
        self.columns = columns
        self.iqr_factor = iqr_factor
        self.clip_quantile = clip_quantile
        self.add_flags = add_flags
        self.bounds_: dict[str, dict[str, float]] = {}
        self.fit_outlier_counts_: dict[str, int] = {}

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TrainFitOutlierHandler":
        target_cols = (
            [c for c in self.columns if c in X.columns]
            if self.columns
            else [
                c
                for c in X.select_dtypes(include=[np.number]).columns
                if c not in ("is_fraud", "Class", "isFraud", "TransactionID")
            ]
        )
        self.bounds_ = {}
        self.fit_outlier_counts_ = {}
        for col in target_cols:
            vals = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if vals.empty:
                continue
            lo_iqr, hi_iqr = detect_iqr_bounds(vals, factor=self.iqr_factor)
            hi_clip = (
                float(np.quantile(vals, self.clip_quantile))
                if self.clip_quantile is not None
                else float("inf")
            )
            lo_clip = float(np.quantile(vals, 0.001)) if self.clip_quantile is not None else float("-inf")
            self.bounds_[col] = {
                "iqr_low": lo_iqr,
                "iqr_high": hi_iqr,
                "clip_low": lo_clip,
                "clip_high": hi_clip,
            }
            self.fit_outlier_counts_[col] = int(((vals < lo_iqr) | (vals > hi_iqr)).sum())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.bounds_:
            return X.copy()
        out = X.copy()
        total_flags = np.zeros(len(out), dtype=int)

        for col, b in self.bounds_.items():
            if col not in out.columns:
                continue
            s = pd.to_numeric(out[col], errors="coerce")
            is_out = ((s < b["iqr_low"]) | (s > b["iqr_high"])).fillna(False).to_numpy(dtype=int)
            total_flags += is_out
            if self.add_flags and col in ("amount", "Amount", "TransactionAmt"):
                out[f"{col}_is_outlier"] = is_out
            if self.clip_quantile is not None:
                out[col] = s.clip(lower=b["clip_low"], upper=b["clip_high"])

        if self.add_flags:
            out["outlier_feature_count"] = total_flags
        return out
