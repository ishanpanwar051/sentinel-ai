"""Unit tests for Phase 2 Dataset Loading, Schema Validation, EDA Summaries, Charts & Reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.config import MLConfig
from ml.data.adapters import downcast_numeric_dtypes
from ml.data.generator import (
    generate_synthetic_creditcard_demo,
    generate_synthetic_ieee_cis_demo,
)
from ml.data.loader import DatasetLoader
from ml.data.validation import validate_dataframe
from ml.eda import run_eda_and_save_reports
from scripts.run_eda import run_phase2_eda


def test_loader_keeps_raw_csv_unchanged_and_validates_creditcard_and_ieee(tmp_path: Path) -> None:
    # Create mini raw CSV files and verify hash invariance after load
    cc_df = generate_synthetic_creditcard_demo(n_rows=400, fraud_rate=0.05, seed=11)
    cc_path = tmp_path / "creditcard.csv"
    cc_df.to_csv(cc_path, index=False)
    cc_sha_before = hashlib.sha256(cc_path.read_bytes()).hexdigest()

    ieee_df = generate_synthetic_ieee_cis_demo(n_rows=400, fraud_rate=0.08, seed=12)
    tx_cols = [c for c in ieee_df.columns if c not in ("DeviceType", "DeviceInfo")]
    id_cols = ["TransactionID", "DeviceType", "DeviceInfo"]
    ieee_tx_path = tmp_path / "train_transaction.csv"
    ieee_id_path = tmp_path / "train_identity.csv"
    ieee_df[tx_cols].to_csv(ieee_tx_path, index=False)
    ieee_df[id_cols].to_csv(ieee_id_path, index=False)
    tx_sha_before = hashlib.sha256(ieee_tx_path.read_bytes()).hexdigest()

    loader = DatasetLoader(MLConfig())

    loaded_cc, meta_cc, rep_cc = loader.load("creditcard", csv_path=cc_path, allow_synthetic_fallback=False)
    assert rep_cc.is_valid
    assert not meta_cc.is_synthetic
    assert len(loaded_cc) == len(cc_df)
    assert hashlib.sha256(cc_path.read_bytes()).hexdigest() == cc_sha_before

    loaded_ieee, meta_ieee, rep_ieee = loader.load(
        "ieee_cis", csv_path=ieee_tx_path, identity_path=ieee_id_path, allow_synthetic_fallback=False
    )
    assert rep_ieee.is_valid
    assert not meta_ieee.is_synthetic
    assert "DeviceType" in loaded_ieee.columns
    assert hashlib.sha256(ieee_tx_path.read_bytes()).hexdigest() == tx_sha_before


def test_loader_strict_mode_raises_and_fallback_marks_synthetic(tmp_path: Path) -> None:
    loader = DatasetLoader(MLConfig())
    missing_cc = tmp_path / "nonexistent_creditcard.csv"
    missing_ieee = tmp_path / "nonexistent_train_transaction.csv"

    with pytest.raises(FileNotFoundError):
        loader.load("creditcard", csv_path=missing_cc, allow_synthetic_fallback=False)

    with pytest.raises(FileNotFoundError):
        loader.load("ieee_cis", csv_path=missing_ieee, allow_synthetic_fallback=False)

    df_cc, meta_cc, rep_cc = loader.load(
        "creditcard", csv_path=missing_cc, allow_synthetic_fallback=True, n_synthetic=1200
    )
    assert rep_cc.is_valid
    assert meta_cc.is_synthetic is True
    assert "SYNTHETIC DEMO" in meta_cc.notes
    assert "V1" in df_cc.columns and "Class" in df_cc.columns

    df_ieee, meta_ieee, rep_ieee = loader.load(
        "ieee_cis", csv_path=missing_ieee, allow_synthetic_fallback=True, n_synthetic=1200
    )
    assert rep_ieee.is_valid
    assert meta_ieee.is_synthetic is True
    assert "ProductCD" in df_ieee.columns and "isFraud" in df_ieee.columns


def test_validation_detects_duplicates_missingness_infinities_and_outliers() -> None:
    df = generate_synthetic_ieee_cis_demo(n_rows=500, fraud_rate=0.06, seed=77)
    # Inject infinity & explicit duplicate IDs
    df.loc[0, "V1"] = np.inf
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)

    rep = validate_dataframe(df, "ieee_cis")
    assert rep.is_valid
    assert rep.duplicate_rows >= 3
    assert rep.primary_key_duplicates >= 3
    assert "V1" in rep.infinite_value_counts
    assert len(rep.missing_value_percentages) > 0
    assert rep.memory_usage_mb > 0.0
    assert rep.amount_outliers_iqr >= 0


def test_downcast_reduces_memory_footprint() -> None:
    df = pd.DataFrame(
        {
            "a": np.ones(5000, dtype=np.float64),
            "b": np.arange(5000, dtype=np.int64),
        }
    )
    reduced = downcast_numeric_dtypes(df)
    assert reduced["a"].dtype == np.float32
    assert reduced.memory_usage(deep=True).sum() < df.memory_usage(deep=True).sum()


def test_eda_summary_and_report_generation_with_charts(tmp_path: Path) -> None:
    loader = DatasetLoader(MLConfig())
    df_ieee, meta_ieee, val_ieee = loader.load(
        "ieee_cis",
        csv_path=tmp_path / "missing.csv",
        allow_synthetic_fallback=True,
        n_synthetic=1500,
    )
    out_dir = tmp_path / "eda_out"
    result = run_eda_and_save_reports(df_ieee, meta_ieee, val_ieee, out_dir)

    summary = result["summary"]
    assert summary["total_rows"] == len(df_ieee)
    assert summary["fraud_count"] == int((df_ieee["isFraud"] == 1).sum())
    assert len(summary["target_correlations"]) > 0
    assert len(summary["correlation_matrix"]) > 0
    assert len(summary["suspicious_patterns"]) > 0
    assert summary["amount_statistics"]["overall_max"] >= summary["amount_statistics"]["overall_median"]

    json_file = Path(result["json_path"])
    md_file = Path(result["markdown_path"])
    assert json_file.exists() and md_file.exists()
    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["dataset_name"] == "ieee_cis_synthetic_demo"

    chart_names = {Path(p).name for p in result["chart_paths"]}
    assert "01_class_imbalance.png" in chart_names
    assert "02_amount_distribution.png" in chart_names
    assert "03_fraud_patterns.png" in chart_names
    assert "04_correlation_matrix.png" in chart_names
    assert "05_missing_values.png" in chart_names
    for p in result["chart_paths"]:
        assert Path(p).stat().st_size > 1000


def test_cli_eda_runner_executes_both_datasets(tmp_path: Path) -> None:
    res = run_phase2_eda(
        datasets=["creditcard", "ieee_cis"],
        output_root=tmp_path / "cli_eda",
        n_synthetic=1200,
        allow_synthetic_fallback=True,
    )
    assert set(res.keys()) == {"creditcard", "ieee_cis"}
    assert res["creditcard"]["is_valid"] is True
    assert res["ieee_cis"]["is_valid"] is True
    assert Path(res["creditcard"]["report_md"]).exists()
    assert Path(res["ieee_cis"]["report_md"]).exists()
