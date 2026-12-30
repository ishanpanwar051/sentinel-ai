"""Dataset adapters for Credit Card Fraud, IEEE-CIS, and Operational Demo datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.config import MLConfig
from ml.data.generator import (
    generate_synthetic_creditcard_demo,
    generate_synthetic_ieee_cis_demo,
    generate_synthetic_transactions,
)
from ml.data.schemas import DatasetMetadata, FeatureOrigin
from ml.data.validation import ValidationReport, validate_dataframe

OPERATIONAL_ALL_FIELDS = [
    "transaction_id",
    "customer_id",
    "amount",
    "timestamp",
    "merchant_id",
    "payment_method",
    "device_info",
    "location",
    "ip_address",
]


def downcast_numeric_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory footprint for 8GB RAM laptops without modifying raw files."""
    out = df.copy()
    for col in out.select_dtypes(include=["float64"]).columns:
        out[col] = out[col].astype("float32")
    for col in out.select_dtypes(include=["int64"]).columns:
        out[col] = pd.to_numeric(out[col], downcast="integer")
    return out


class CreditCardDatasetAdapter:
    """Adapter for the public ULB/Kaggle Credit Card Fraud dataset (creditcard.csv)."""

    def load(
        self, file_path: Path, nrows: int | None = None
    ) -> tuple[pd.DataFrame, DatasetMetadata, ValidationReport]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Credit Card Fraud dataset not found at '{file_path}'. "
                "Place creditcard.csv in ml/data/raw/ or use load_or_demo()."
            )
        df = pd.read_csv(file_path, nrows=nrows)
        report = validate_dataframe(df, "creditcard")
        actual_cols = [c for c in df.columns if c != "Class"]
        provenance: dict[str, FeatureOrigin] = {c: "public_dataset" for c in actual_cols}
        metadata = DatasetMetadata(
            dataset_name="credit_card_fraud_ulb",
            dataset_source=str(file_path),
            is_synthetic=False,
            target_column="Class",
            timestamp_column="Time",
            id_column=None,
            actual_columns=actual_cols,
            unavailable_operational_fields=[
                "customer_id",
                "merchant_id",
                "payment_method",
                "device_info",
                "location",
                "ip_address",
            ],
            feature_provenance=provenance,
            notes=(
                "Public ULB Credit Card Fraud dataset provides PCA components V1-V28, Time, and Amount. "
                "Customer ID, merchant, device, location, and IP are NOT present in this dataset and are never fabricated."
            ),
        )
        return df, metadata, report

    def load_or_demo(
        self,
        file_path: Path,
        n_synthetic: int = 12000,
        seed: int = 42,
        nrows: int | None = None,
    ) -> tuple[pd.DataFrame, DatasetMetadata, ValidationReport]:
        if file_path.exists():
            return self.load(file_path, nrows=nrows)
        df = generate_synthetic_creditcard_demo(n_rows=n_synthetic, seed=seed)
        report = validate_dataframe(df, "creditcard")
        actual_cols = [c for c in df.columns if c != "Class"]
        provenance: dict[str, FeatureOrigin] = {c: "simulated_demo" for c in actual_cols}
        metadata = DatasetMetadata(
            dataset_name="credit_card_fraud_synthetic_demo",
            dataset_source="synthetic_demo_creditcard_generator",
            is_synthetic=True,
            target_column="Class",
            timestamp_column="Time",
            id_column=None,
            actual_columns=actual_cols,
            unavailable_operational_fields=[
                "customer_id",
                "merchant_id",
                "payment_method",
                "device_info",
                "location",
                "ip_address",
            ],
            feature_provenance=provenance,
            notes=(
                "SYNTHETIC DEMO DATASET (creditcard.csv unavailable): Simulates PCA V1-V28, Time, and Amount "
                "solely for pipeline validation and EDA. Never cite as public Kaggle metrics."
            ),
        )
        return df, metadata, report


class IEEECISDatasetAdapter:
    """Adapter for the IEEE-CIS Fraud Detection dataset (train_transaction.csv + optional train_identity.csv)."""

    def load(
        self,
        transaction_path: Path,
        identity_path: Path | None = None,
        nrows: int | None = None,
        downcast: bool = True,
    ) -> tuple[pd.DataFrame, DatasetMetadata, ValidationReport]:
        if not transaction_path.exists():
            raise FileNotFoundError(
                f"IEEE-CIS train_transaction.csv not found at '{transaction_path}'. "
                "Place IEEE-CIS CSV files in ml/data/raw/ or use load_or_demo()."
            )
        df_tx = pd.read_csv(transaction_path, nrows=nrows)
        if identity_path and identity_path.exists():
            df_id = pd.read_csv(identity_path)
            df = df_tx.merge(df_id, on="TransactionID", how="left")
        else:
            df = df_tx
        if downcast:
            df = downcast_numeric_dtypes(df)

        report = validate_dataframe(df, "ieee_cis")
        actual_cols = [c for c in df.columns if c != "isFraud"]
        provenance: dict[str, FeatureOrigin] = {c: "public_dataset" for c in actual_cols}
        unavailable = []
        if "DeviceInfo" not in df.columns:
            unavailable.append("device_info")
        unavailable.extend(["ip_address", "merchant_id"])

        metadata = DatasetMetadata(
            dataset_name="ieee_cis_fraud_detection",
            dataset_source=str(transaction_path),
            is_synthetic=False,
            target_column="isFraud",
            timestamp_column="TransactionDT",
            id_column="TransactionID",
            actual_columns=actual_cols,
            unavailable_operational_fields=unavailable,
            feature_provenance=provenance,
            notes=(
                "Public IEEE-CIS dataset provides TransactionDT, TransactionAmt, ProductCD, card1-6, addr1-2, "
                "email domains, V-features, and optional DeviceType/DeviceInfo. Exact IP and merchant IDs are unavailable."
            ),
        )
        return df, metadata, report

    def load_or_demo(
        self,
        transaction_path: Path,
        identity_path: Path | None = None,
        n_synthetic: int = 12000,
        seed: int = 42,
        nrows: int | None = None,
    ) -> tuple[pd.DataFrame, DatasetMetadata, ValidationReport]:
        if transaction_path.exists():
            return self.load(transaction_path, identity_path=identity_path, nrows=nrows)
        df = generate_synthetic_ieee_cis_demo(n_rows=n_synthetic, seed=seed)
        report = validate_dataframe(df, "ieee_cis")
        actual_cols = [c for c in df.columns if c != "isFraud"]
        provenance: dict[str, FeatureOrigin] = {c: "simulated_demo" for c in actual_cols}
        metadata = DatasetMetadata(
            dataset_name="ieee_cis_synthetic_demo",
            dataset_source="synthetic_demo_ieee_cis_generator",
            is_synthetic=True,
            target_column="isFraud",
            timestamp_column="TransactionDT",
            id_column="TransactionID",
            actual_columns=actual_cols,
            unavailable_operational_fields=["ip_address", "merchant_id"],
            feature_provenance=provenance,
            notes=(
                "SYNTHETIC DEMO DATASET (train_transaction.csv unavailable): Simulates IEEE-CIS schema "
                "with missingness and realistic ProductCD/DeviceType patterns for development EDA only."
            ),
        )
        return df, metadata, report


class OperationalDemoDatasetAdapter:
    """Adapter for the full operational schema (either real CSV if provided or labelled synthetic demo)."""

    def load_or_generate(
        self,
        config: MLConfig,
        csv_path: Path | None = None,
        n_transactions: int = 20000,
    ) -> tuple[pd.DataFrame, DatasetMetadata, ValidationReport]:
        if csv_path and csv_path.exists():
            df = pd.read_csv(csv_path)
            is_synthetic = bool(
                "dataset_source" in df.columns and (df["dataset_source"] == "synthetic_demo").all()
            )
            source = str(csv_path)
        else:
            df = generate_synthetic_transactions(
                n_transactions=n_transactions, seed=config.random_state
            )
            is_synthetic = True
            source = "synthetic_demo_generator"

        report = validate_dataframe(df, "operational")
        origin: FeatureOrigin = "simulated_demo" if is_synthetic else "public_dataset"
        provenance: dict[str, FeatureOrigin] = {
            col: origin for col in OPERATIONAL_ALL_FIELDS if col in df.columns
        }
        for derived in config.numeric_features:
            if derived not in provenance:
                provenance[derived] = "derived_behavioural"

        metadata = DatasetMetadata(
            dataset_name="operational_transactions_demo" if is_synthetic else "operational_transactions",
            dataset_source=source,
            is_synthetic=is_synthetic,
            target_column="is_fraud",
            timestamp_column="timestamp",
            id_column="transaction_id",
            actual_columns=[c for c in df.columns if c != "is_fraud"],
            unavailable_operational_fields=[],
            feature_provenance=provenance,
            notes=(
                "SYNTHETIC DEMO DATASET FOR DEVELOPMENT ONLY: Simulates multi-customer financial transactions "
                "with full operational fields to exercise causal behavioural profiling and real-time SHAP explanations."
                if is_synthetic
                else "Operational transaction dataset."
            ),
        )
        return df, metadata, report
