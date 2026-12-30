"""Central configuration for SentinelAI ML pipeline, features, and artifacts."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class MLConfig:
    """Immutable configuration for training, evaluation, and inference."""

    root_dir: Path = ROOT_DIR
    data_raw_dir: Path = ROOT_DIR / "ml" / "data" / "raw"
    data_processed_dir: Path = ROOT_DIR / "ml" / "data" / "processed"
    models_dir: Path = Path(os.getenv("MODEL_ARTIFACTS_DIR", str(ROOT_DIR / "models")))
    mlruns_dir: Path = ROOT_DIR / "mlruns"
    mlflow_tracking_uri: str = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT_DIR / 'mlruns' / 'mlflow.db').as_posix()}"
    )
    mlflow_experiment_name: str = os.getenv(
        "MLFLOW_EXPERIMENT_NAME", "SentinelAI-Fraud-Detection"
    )
    registered_model_name: str = os.getenv(
        "ACTIVE_MODEL_NAME", "SentinelAI_Fraud_Detector"
    )
    random_state: int = 42
    test_size: float = 0.20
    val_size: float = 0.20
    cv_folds: int = 5

    # Risk score thresholds (0-29 Low, 30-69 Medium, 70-100 High)
    low_risk_max: int = 29
    medium_risk_max: int = 69

    # Feature specifications for the operational transaction engine
    numeric_features: tuple[str, ...] = (
        "amount",
        "tx_amount_log",
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        "is_night_tx",
        "hour_sin",
        "hour_cos",
        "has_customer_history",
        "prior_tx_count",
        "amount_vs_customer_avg_ratio",
        "amount_zscore_customer",
        "amount_exceeds_customer_max",
        "tx_count_last_1h",
        "tx_count_last_24h",
        "time_since_last_tx_hours",
        "is_new_device",
        "is_new_location",
        "is_new_ip_prefix",
        "is_unusual_hour",
        "failed_attempts_last_24h",
        "spending_velocity_ratio_7d_vs_30d",
        "is_international_ip_mismatch",
    )
    categorical_features: tuple[str, ...] = (
        "payment_method",
        "merchant_category",
        "device_type",
    )
    supported_payment_methods: tuple[str, ...] = (
        "credit_card",
        "debit_card",
        "digital_wallet",
        "wire_transfer",
        "crypto_gateway",
    )
    risk_labels: dict[str, str] = field(
        default_factory=lambda: {
            "low": "Low Risk",
            "medium": "Medium Risk",
            "high": "High Risk",
        }
    )

    @property
    def bundle_path(self) -> Path:
        return self.models_dir / "sentinel_model_bundle.joblib"

    @property
    def comparison_path(self) -> Path:
        return self.models_dir / "model_comparison.json"

    @property
    def reference_stats_path(self) -> Path:
        return self.models_dir / "reference_stats.json"

    @property
    def global_shap_path(self) -> Path:
        return self.models_dir / "global_shap_importance.json"

    @property
    def eda_summary_path(self) -> Path:
        return self.models_dir / "eda_summary.json"
