"""
Leakage-free train-only feature selection combining:
1. Near-zero variance filtering
2. High-collinearity pruning (Pearson |r| > threshold)
3. Supervised Mutual Information ranking strictly fit on (X_train, y_train)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif


class TrainFitFeatureSelector(BaseEstimator, TransformerMixin):
    """Selects informative, non-redundant features strictly from the training fold."""

    def __init__(
        self,
        variance_threshold: float = 1e-5,
        correlation_threshold: float = 0.98,
        max_features: int | None = None,
        min_mi_score: float = 0.0,
        random_state: int = 42,
    ) -> None:
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.max_features = max_features
        self.min_mi_score = min_mi_score
        self.random_state = random_state

        self.selected_features_: list[str] = []
        self.dropped_low_variance_: list[str] = []
        self.dropped_collinear_: list[str] = []
        self.dropped_low_mi_: list[str] = []
        self.mi_scores_: dict[str, float] = {}

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray, feature_names: list[str] | None = None) -> "TrainFitFeatureSelector":
        if isinstance(X, pd.DataFrame):
            df = X.copy()
            cols = list(df.columns)
        else:
            arr = np.asarray(X, dtype=np.float64)
            cols = feature_names or [f"f_{i}" for i in range(arr.shape[1])]
            df = pd.DataFrame(arr, columns=cols)

        y_arr = np.asarray(y, dtype=int)

        # 1. Variance filter
        variances = df.var(axis=0, numeric_only=True).fillna(0.0)
        self.dropped_low_variance_ = [c for c in cols if float(variances.get(c, 0.0)) <= self.variance_threshold]
        kept = [c for c in cols if c not in self.dropped_low_variance_]

        if not kept:
            self.selected_features_ = list(cols)
            return self

        # 2. Mutual Information on training split only
        mi_vals = mutual_info_classif(
            df[kept].fillna(0.0).to_numpy(dtype=np.float64),
            y_arr,
            random_state=self.random_state,
        )
        self.mi_scores_ = {c: round(float(v), 6) for c, v in zip(kept, mi_vals)}

        # 3. High collinearity pruning: keep the feature with higher MI
        self.dropped_collinear_ = []
        if len(kept) > 1 and self.correlation_threshold < 1.0:
            corr_mat = df[kept].corr().abs()
            ordered_by_mi = sorted(kept, key=lambda c: self.mi_scores_[c], reverse=True)
            retained: list[str] = []
            for cand in ordered_by_mi:
                is_redundant = any(
                    float(corr_mat.loc[cand, prev]) >= self.correlation_threshold
                    for prev in retained
                )
                if is_redundant:
                    self.dropped_collinear_.append(cand)
                else:
                    retained.append(cand)
            kept = retained

        # 4. Minimum MI & top-K cap
        self.dropped_low_mi_ = [c for c in kept if self.mi_scores_[c] < self.min_mi_score]
        kept = [c for c in kept if c not in self.dropped_low_mi_]
        kept.sort(key=lambda c: self.mi_scores_[c], reverse=True)

        if self.max_features is not None and len(kept) > self.max_features:
            self.dropped_low_mi_.extend(kept[self.max_features :])
            kept = kept[: self.max_features]

        # Safety guard: preserve at least top 3 features if aggressive filtering emptied set
        if not kept:
            kept = sorted(cols, key=lambda c: self.mi_scores_.get(c, 0.0), reverse=True)[: min(3, len(cols))]

        self.selected_features_ = kept
        return self

    def transform(self, X: pd.DataFrame | np.ndarray, feature_names: list[str] | None = None) -> np.ndarray:
        if not self.selected_features_:
            raise RuntimeError("TrainFitFeatureSelector must be fitted before transform().")
        if isinstance(X, pd.DataFrame):
            return X[self.selected_features_].to_numpy(dtype=np.float64)
        arr = np.asarray(X, dtype=np.float64)
        cols = feature_names or [f"f_{i}" for i in range(arr.shape[1])]
        idx_map = {c: i for i, c in enumerate(cols)}
        indices = [idx_map[c] for c in self.selected_features_]
        return arr[:, indices]

    def get_report(self) -> dict[str, Any]:
        return {
            "selected_count": len(self.selected_features_),
            "selected_features": self.selected_features_,
            "dropped_low_variance": self.dropped_low_variance_,
            "dropped_collinear": self.dropped_collinear_,
            "dropped_low_mi": self.dropped_low_mi_,
            "top_mi_scores": dict(
                sorted(self.mi_scores_.items(), key=lambda x: x[1], reverse=True)[:15]
            ),
        }
