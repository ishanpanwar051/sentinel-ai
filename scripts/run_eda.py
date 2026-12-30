"""
Reusable CLI script for Phase 2 Dataset Loading, Validation, and Exploratory Data Analysis.
Runs cleanly across Credit Card Fraud, IEEE-CIS, or both without mutating raw CSVs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.config import ROOT_DIR, MLConfig
from ml.data.loader import DatasetLoader
from ml.eda import run_eda_and_save_reports


def run_phase2_eda(
    datasets: list[str],
    output_root: Path | None = None,
    n_synthetic: int = 12000,
    allow_synthetic_fallback: bool = True,
) -> dict[str, dict]:
    cfg = MLConfig()
    loader = DatasetLoader(cfg)
    base_out = output_root or (ROOT_DIR / "reports" / "eda")
    results: dict[str, dict] = {}

    for ds in datasets:
        df, metadata, val_report = loader.load(
            dataset_type=ds,
            allow_synthetic_fallback=allow_synthetic_fallback,
            n_synthetic=n_synthetic,
        )
        out_dir = base_out / ds
        res = run_eda_and_save_reports(df, metadata, val_report, out_dir)
        results[ds] = {
            "dataset_name": metadata.dataset_name,
            "is_synthetic": metadata.is_synthetic,
            "is_valid": val_report.is_valid,
            "rows": res["summary"]["total_rows"],
            "fraud_rate": res["summary"]["fraud_rate"],
            "duplicate_rows": res["summary"]["duplicate_summary"]["exact_duplicate_rows"],
            "missing_columns": len(res["summary"]["missing_values"]),
            "report_md": res["markdown_path"],
            "report_json": res["json_path"],
            "charts": res["chart_paths"],
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SentinelAI Phase 2 Dataset Validation & EDA.")
    parser.add_argument(
        "--dataset",
        choices=["creditcard", "ieee_cis", "operational", "all"],
        default="all",
        help="Target dataset(s) to validate and analyze.",
    )
    parser.add_argument(
        "--n-synthetic",
        type=int,
        default=12000,
        help="Number of rows when falling back to synthetic demo generation.",
    )
    parser.add_argument(
        "--strict-raw",
        action="store_true",
        help="Fail instead of falling back to synthetic demo if raw CSV is absent.",
    )
    args = parser.parse_args()

    selected = ["creditcard", "ieee_cis"] if args.dataset == "all" else [args.dataset]
    out = run_phase2_eda(
        datasets=selected,
        n_synthetic=args.n_synthetic,
        allow_synthetic_fallback=not args.strict_raw,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
