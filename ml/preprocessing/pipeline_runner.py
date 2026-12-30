"""
End-to-end reusable, leakage-free ML preprocessing & feature engineering pipeline.

Guarantees:
1. Chronological train / validation / test split before fitting ANY cross-row stats.
2. Train-only fitting for frequency encoders, outlier fences, imputers, scalers,
   categorical encoders, and feature selectors.
3. Reproducible serialization via joblib (`save()` / `load()`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ml.config import ROOT_DIR, MLConfig
from ml.data.loader import DatasetLoader
from ml.features.engineering import (
    TrainFitGroupAndFrequencyEncoder,
    add_transaction_time_and_amount_features,
)
from ml.features.pipeline import TabularFeatureTransformer
from ml.features.selection import TrainFitFeatureSelector
from ml.preprocessing.cleaner import (
    LeakageFreeImputer,
    clean_operational_dataframe,
    clean_public_dataframe,
)
from ml.preprocessing.imbalance import (
    compute_class_imbalance_stats,
    evaluate_smote_strictly_inside_cv,
)
from ml.preprocessing.outliers import TrainFitOutlierHandler


def chronological_split(
    df: pd.DataFrame,
    target_col: str,
    val_size: float = 0.20,
    test_size: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically (60% train / 20% val / 20% test) to simulate real-world deployment."""
    n = len(df)
    train_end = int(n * (1.0 - val_size - test_size))
    val_end = int(n * (1.0 - test_size))
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    if (
        int((train_df[target_col] == 1).sum()) < 5
        or int((val_df[target_col] == 1).sum()) < 3
        or int((test_df[target_col] == 1).sum()) < 3
    ):
        from sklearn.model_selection import train_test_split

        train_val, test_df = train_test_split(
            df, test_size=test_size, stratify=df[target_col], random_state=42
        )
        rel_val = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(
            train_val, test_size=rel_val, stratify=train_val[target_col], random_state=42
        )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


@dataclass
class FraudPreprocessingPipeline:
    """Reproducible, train-fit preprocessing pipeline for CreditCard, IEEE-CIS, and Operational schemas."""

    dataset_type: str
    max_features: int | None = None
    correlation_threshold: float = 0.98
    random_state: int = 42

    # Fitted artifacts (set strictly during fit() on train_df)
    target_col_: str = ""
    amount_col_: str | None = None
    freq_encoder_: TrainFitGroupAndFrequencyEncoder | None = None
    outlier_handler_: TrainFitOutlierHandler | None = None
    imputer_: LeakageFreeImputer | None = None
    feature_transformer_: TabularFeatureTransformer | None = None
    feature_selector_: TrainFitFeatureSelector | None = None
    raw_feature_cols_: list[str] = field(default_factory=list)
    all_transformed_names_: list[str] = field(default_factory=list)
    selected_feature_names_: list[str] = field(default_factory=list)
    is_fitted_: bool = False

    def _resolve_schema_columns(self, df: pd.DataFrame) -> tuple[str, str | None, list[str], str | None]:
        if self.dataset_type == "creditcard":
            return "Class", "Amount", [], None
        if self.dataset_type == "ieee_cis":
            freq_cols = [c for c in ("card1", "ProductCD", "P_emaildomain", "addr1") if c in df.columns]
            return "isFraud", "TransactionAmt", freq_cols, "ProductCD"
        if self.dataset_type == "operational":
            freq_cols = [c for c in ("payment_method", "merchant_category") if c in df.columns]
            return "is_fraud", "amount", freq_cols, "payment_method"
        raise ValueError(f"Unsupported dataset_type '{self.dataset_type}'")

    def prepare_base_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Clean duplicates/invalid records and compute deterministic row/causal features."""
        if self.dataset_type == "operational":
            cleaned, clean_stats = clean_operational_dataframe(df)
        elif self.dataset_type == "creditcard":
            cleaned, clean_stats = clean_public_dataframe(df, "Class", "Time")
        elif self.dataset_type == "ieee_cis":
            cleaned, clean_stats = clean_public_dataframe(df, "isFraud", "TransactionDT")
        else:
            raise ValueError(f"Unsupported dataset_type '{self.dataset_type}'")

        engineered = add_transaction_time_and_amount_features(cleaned, self.dataset_type)
        return engineered, clean_stats

    def fit(self, train_df: pd.DataFrame) -> "FraudPreprocessingPipeline":
        """Fit all cross-row preprocessing stages strictly on the training split."""
        target_col, amount_col, freq_cols, group_col = self._resolve_schema_columns(train_df)
        self.target_col_ = target_col
        self.amount_col_ = amount_col

        y_train = train_df[target_col].to_numpy(dtype=int)

        # 1. Train-only frequency & group amount encoding
        self.freq_encoder_ = TrainFitGroupAndFrequencyEncoder(
            freq_columns=freq_cols, group_col=group_col, amount_col=amount_col
        )
        df_step1 = self.freq_encoder_.fit_transform(train_df)

        # Identify candidate numeric and categorical columns (exclude target & raw IDs/timestamps)
        exclude = {
            target_col,
            "TransactionID",
            "transaction_id",
            "customer_id",
            "timestamp",
            "fraud_pattern",
            "dataset_source",
            "ip_address",
            "device_info",
            "location",
            "merchant_id",
            "home_country",
            "ip_country",
            "tx_status",
        }
        num_cols = [
            c
            for c in df_step1.select_dtypes(include=[np.number]).columns
            if c not in exclude
        ]
        cat_cols = [
            c
            for c in df_step1.select_dtypes(include=["object", "category", "string"]).columns
            if c not in exclude
        ]

        # 2. Train-only outlier bounds & flagging
        outlier_target_cols = [c for c in num_cols if c in ("amount", "Amount", "TransactionAmt", "pca_l2_norm")]
        self.outlier_handler_ = TrainFitOutlierHandler(
            columns=outlier_target_cols or num_cols[:5],
            iqr_factor=3.0,
            clip_quantile=0.999,
            add_flags=True,
        )
        df_step2 = self.outlier_handler_.fit_transform(df_step1)

        # Recompute numeric cols to include newly added outlier flags
        num_cols = [
            c
            for c in df_step2.select_dtypes(include=[np.number]).columns
            if c not in exclude
        ]
        self.raw_feature_cols_ = num_cols + cat_cols

        # 3. Train-only missing value imputation
        self.imputer_ = LeakageFreeImputer(numeric_cols=num_cols, categorical_cols=cat_cols)
        df_step3 = self.imputer_.fit_transform(df_step2[self.raw_feature_cols_])

        # 4. Train-only scaling (RobustScaler) & categorical encoding (OrdinalEncoder)
        self.feature_transformer_ = TabularFeatureTransformer(
            numeric_features=num_cols, categorical_features=cat_cols
        )
        X_scaled = self.feature_transformer_.fit_transform(df_step3)
        self.all_transformed_names_ = list(self.feature_transformer_.feature_names_ or self.raw_feature_cols_)

        # 5. Train-only feature selection (variance + collinearity + Mutual Information)
        self.feature_selector_ = TrainFitFeatureSelector(
            variance_threshold=1e-5,
            correlation_threshold=self.correlation_threshold,
            max_features=self.max_features,
            random_state=self.random_state,
        )
        self.feature_selector_.fit(X_scaled, y_train, feature_names=self.all_transformed_names_)
        self.selected_feature_names_ = list(self.feature_selector_.selected_features_)
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform validation, test, or live records reproducibly without re-fitting."""
        if not self.is_fitted_:
            raise RuntimeError("FraudPreprocessingPipeline must be fitted before transform().")
        assert self.freq_encoder_ is not None
        assert self.outlier_handler_ is not None
        assert self.imputer_ is not None
        assert self.feature_transformer_ is not None
        assert self.feature_selector_ is not None

        df_1 = self.freq_encoder_.transform(df)
        df_2 = self.outlier_handler_.transform(df_1)
        df_3 = self.imputer_.transform(df_2[self.raw_feature_cols_])
        X_scaled = self.feature_transformer_.transform(df_3)
        return self.feature_selector_.transform(X_scaled, feature_names=self.all_transformed_names_)

    def transform_to_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        arr = self.transform(df)
        return pd.DataFrame(arr, columns=self.selected_feature_names_, index=df.index)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "FraudPreprocessingPipeline":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FraudPreprocessingPipeline, got {type(obj).__name__}")
        return obj


def run_preprocessing_workflow(
    dataset_type: str = "operational",
    n_synthetic: int = 12000,
    max_features: int | None = 25,
    output_dir: Path | None = None,
    config: MLConfig | None = None,
) -> dict[str, Any]:
    """Execute full Phase 3 preprocessing, save pipeline + manifest, and verify SMOTE-in-CV."""
    cfg = config or MLConfig()
    loader = DatasetLoader(cfg)
    raw_df, metadata, val_report = loader.load(
        dataset_type=dataset_type,
        allow_synthetic_fallback=True,
        n_synthetic=n_synthetic,
    )
    if not val_report.is_valid:
        raise ValueError(f"Validation failed for {dataset_type}: {val_report.errors}")

    pipe = FraudPreprocessingPipeline(
        dataset_type=dataset_type,
        max_features=max_features,
        random_state=cfg.random_state,
    )
    base_df, clean_stats = pipe.prepare_base_features(raw_df)
    target_col = metadata.target_column
    train_df, val_df, test_df = chronological_split(
        base_df, target_col=target_col, val_size=cfg.val_size, test_size=cfg.test_size
    )

    pipe.fit(train_df)
    X_train = pipe.transform(train_df)
    X_val = pipe.transform(val_df)
    X_test = pipe.transform(test_df)

    y_train = train_df[target_col].to_numpy(dtype=int)
    y_val = val_df[target_col].to_numpy(dtype=int)
    y_test = test_df[target_col].to_numpy(dtype=int)

    imbalance_train = compute_class_imbalance_stats(y_train)
    smote_cv_report = evaluate_smote_strictly_inside_cv(
        estimator=LogisticRegression(max_iter=1000, random_state=cfg.random_state),
        X_train=X_train,
        y_train=y_train,
        n_splits=5,
        sampling_strategy=0.20,
        random_state=cfg.random_state,
    )

    out_root = output_dir or (ROOT_DIR / "models" / "preprocessing")
    out_root.mkdir(parents=True, exist_ok=True)
    pipe_path = pipe.save(out_root / f"{dataset_type}_preprocessor.joblib")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_type": dataset_type,
        "dataset_name": metadata.dataset_name,
        "is_synthetic": metadata.is_synthetic,
        "cleaning_summary": clean_stats,
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "train_imbalance": imbalance_train,
        "val_fraud_rate": round(float(y_val.mean()), 6),
        "test_fraud_rate": round(float(y_test.mean()), 6),
        "outlier_counts_train": pipe.outlier_handler_.fit_outlier_counts_ if pipe.outlier_handler_ else {},
        "feature_selection": pipe.feature_selector_.get_report() if pipe.feature_selector_ else {},
        "output_shapes": {
            "X_train": list(X_train.shape),
            "X_val": list(X_val.shape),
            "X_test": list(X_test.shape),
        },
        "smote_in_cv_verification": smote_cv_report,
        "saved_pipeline_path": str(pipe_path),
    }
    manifest_path = out_root / f"{dataset_type}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
