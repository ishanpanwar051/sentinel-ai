"""Reusable CLI entrypoint for Phase 3 Preprocessing & Feature Engineering Pipeline."""

from __future__ import annotations

import argparse
import json

from ml.preprocessing.pipeline_runner import run_preprocessing_workflow


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SentinelAI Phase 3 preprocessing pipeline and save fitted transformers."
    )
    parser.add_argument(
        "--dataset",
        choices=["operational", "creditcard", "ieee_cis", "all"],
        default="all",
        help="Target dataset schema to preprocess.",
    )
    parser.add_argument("--n-synthetic", type=int, default=12000)
    parser.add_argument("--max-features", type=int, default=25)
    args = parser.parse_args()

    targets = ["operational", "creditcard", "ieee_cis"] if args.dataset == "all" else [args.dataset]
    summary: dict[str, dict] = {}
    for ds in targets:
        manifest = run_preprocessing_workflow(
            dataset_type=ds,
            n_synthetic=args.n_synthetic,
            max_features=args.max_features,
        )
        summary[ds] = {
            "dataset_name": manifest["dataset_name"],
            "is_synthetic": manifest["is_synthetic"],
            "output_shapes": manifest["output_shapes"],
            "selected_features_count": manifest["feature_selection"]["selected_count"],
            "smote_cv_mean_pr_auc": manifest["smote_in_cv_verification"]["mean_pr_auc"],
            "saved_pipeline_path": manifest["saved_pipeline_path"],
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
