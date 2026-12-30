"""Scikit-learn feature preprocessing pipeline (scaling + categorical encoding)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler


@dataclass
class TabularFeatureTransformer:
    """Leakage-free feature transformer producing clean float arrays and exact feature names."""

    numeric_features: list[str]
    categorical_features: list[str]
    categorical_strategy: str = "ordinal"
    transformer_: ColumnTransformer | None = None
    feature_names_: list[str] | None = None

    def fit(self, X: pd.DataFrame) -> "TabularFeatureTransformer":
        num_cols = [c for c in self.numeric_features if c in X.columns]
        cat_cols = [c for c in self.categorical_features if c in X.columns]

        transformers = []
        if num_cols:
            num_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                ]
            )
            transformers.append(("num", num_pipe, num_cols))

        if cat_cols:
            if self.categorical_strategy == "onehot":
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            else:
                encoder = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                )
            cat_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                    ("encoder", encoder),
                ]
            )
            transformers.append(("cat", cat_pipe, cat_cols))

        self.transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.transformer_.fit(X)
        if cat_cols and self.categorical_strategy == "onehot":
            cat_enc = self.transformer_.named_transformers_["cat"].named_steps["encoder"]
            cat_out = list(cat_enc.get_feature_names_out(cat_cols))
            self.feature_names_ = num_cols + cat_out
        else:
            self.feature_names_ = num_cols + cat_cols
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.transformer_ is None:
            raise RuntimeError("TabularFeatureTransformer must be fitted before transform().")
        arr = self.transformer_.transform(X)
        return np.asarray(arr, dtype=np.float64)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform_to_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        arr = self.transform(X)
        return pd.DataFrame(arr, columns=self.feature_names_, index=X.index)
