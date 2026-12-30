"""Reusable CLI script for Phase 5 Model Evaluation, Calibration & Final Selection."""

from __future__ import annotations

import argparse
import json

from ml.evaluation.evaluator import run_phase5_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SentinelAI Phase 5 evaluation and selection.")
    parser.add_argument(
        "--dataset",
        choices=["operational", "creditcard", "ieee_cis"],
        default="operational",
    )
    parser.add_argument("--n-synthetic", type=int, default=20000)
    parser.add_argument("--max-fpr", type=float, default=0.03)
    parser.add_argument("--min-recall", type=float, default=0.85)
    args = parser.parse_args()

    out = run_phase5_evaluation(
        dataset_type=args.dataset,
        n_synthetic=args.n_synthetic,
        max_fpr_target=args.max_fpr,
        min_recall_target=args.min_recall,
    )
    s = out["summary"]
    print(
        json.dumps(
            {
                "selected_champion": s["selected_champion"],
                "calibration_method": s["champion_calibration_method"],
                "optimal_threshold": s["champion_optimal_threshold"],
                "calibrated_test_metrics": {
                    k: v
                    for k, v in s["champion_calibrated_test_metrics"].items()
                    if k != "curves"
                },
                "error_analysis_test": {
                    "fp_count": s["error_analysis_test"]["false_positives"].get("count"),
                    "fn_count": s["error_analysis_test"]["false_negatives"].get("count"),
                },
                "report_md": out["report_md"],
                "charts_count": len(out["charts"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
