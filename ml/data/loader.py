"""Unified dataset loading pipeline keeping raw CSV files read-only and unchanged."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.config import MLConfig
from ml.data.adapters import (
    CreditCardDatasetAdapter,
    IEEECISDatasetAdapter,
    OperationalDemoDatasetAdapter,
)
from ml.data.schemas import DatasetMetadata
from ml.data.validation import ValidationReport


class DatasetLoader:
    """Central dataset loader supporting Credit Card Fraud, IEEE-CIS, and Operational CSVs."""

    def __init__(self, config: MLConfig | None = None) -> None:
        self.config = config or MLConfig()

    def load(
        self,
        dataset_type: str,
        csv_path: Path | None = None,
        identity_path: Path | None = None,
        nrows: int | None = None,
        allow_synthetic_fallback: bool = True,
        n_synthetic: int = 12000,
    ) -> tuple[pd.DataFrame, DatasetMetadata, ValidationReport]:
        """
        Load and validate a dataset without mutating raw CSV source files.

        When `allow_synthetic_fallback=True` and raw CSV files do not exist, returns
        a clearly labelled `synthetic_demo` dataset matching the exact target schema.
        """
        if dataset_type == "creditcard":
            target_path = csv_path or (self.config.data_raw_dir / "creditcard.csv")
            adapter = CreditCardDatasetAdapter()
            if allow_synthetic_fallback:
                return adapter.load_or_demo(
                    target_path,
                    n_synthetic=n_synthetic,
                    seed=self.config.random_state,
                    nrows=nrows,
                )
            return adapter.load(target_path, nrows=nrows)

        if dataset_type == "ieee_cis":
            tx_path = csv_path or (self.config.data_raw_dir / "train_transaction.csv")
            id_path = identity_path or (self.config.data_raw_dir / "train_identity.csv")
            adapter = IEEECISDatasetAdapter()
            if allow_synthetic_fallback:
                return adapter.load_or_demo(
                    tx_path,
                    identity_path=id_path,
                    n_synthetic=n_synthetic,
                    seed=self.config.random_state,
                    nrows=nrows,
                )
            return adapter.load(tx_path, identity_path=id_path, nrows=nrows)

        if dataset_type == "operational":
            adapter_op = OperationalDemoDatasetAdapter()
            return adapter_op.load_or_generate(
                self.config, csv_path=csv_path, n_transactions=n_synthetic
            )

        raise ValueError(
            f"Unsupported dataset_type '{dataset_type}'. Choose 'creditcard', 'ieee_cis', or 'operational'."
        )
