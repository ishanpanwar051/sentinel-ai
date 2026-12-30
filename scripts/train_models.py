"""Reusable CLI training script for SentinelAI Phase 4 Model Training & Comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.training.train_pipeline import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare SentinelAI 6-model suite.")
    parser.add_argument(
        "--dataset",
        choices=["operational", "creditcard", "ieee_cis"],
        default="operational",
    )
    parser.add_argument("--path", type=Path, default=None)
    parser.add_argument("--identity-path", type=Path, default=None)
    parser.add_argument("--n-synthetic", type=int, default=20000)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--strict-raw", action="store_true")
    args = parser.parse_args()

    res = run_training_pipeline(
        dataset_type=args.dataset,
        dataset_path=args.path,
        identity_path=args.identity_path,
        n_synthetic=args.n_synthetic,
        allow_synthetic_fallback=not args.strict_raw,
        cv_folds=args.cv_folds,
    )
    summary = {
        "champion_model": res["champion_model"],
        "model_version": res["model_version"],
        "selection_criterion": res["selection_criterion"],
        "comparison_report": res.get("comparison_report"),
        "models": [
            {
                "name": m["model_name"],
                "family": m["model_family"],
                "pr_auc": m["test_metrics"]["pr_auc"],
                "roc_auc": m["test_metrics"]["roc_auc"],
                "f1": m["test_metrics"]["f1_score"],
                "precision": m["test_metrics"]["precision"],
                "recall": m["test_metrics"]["recall"],
                "fpr": m["test_metrics"]["false_positive_rate"],
                "train_time_s": m["training_time_seconds"],
                "saved_artifact": m["saved_artifact_path"],
            }
            for m in res["models"]
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
