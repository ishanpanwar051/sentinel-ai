"""Automated tests for Phase 5 Evaluation, Threshold Optimization, Calibration, FP/FN Analysis & Selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.evaluation.evaluator import (
    analyze_fp_and_fn_errors,
    compute_operational_selection_score,
    evaluate_threshold_sweep,
    run_phase5_evaluation,
)


def test_operational_selection_score_never_uses_accuracy_alone() -> None:
    # Model A: high accuracy/FPR=0.001 but terrible recall=0.10 (misses 90% of fraud)
    # Model B: balanced high recall=0.92, precision=0.91, pr_auc=0.95, fpr=0.003
    m_low_recall = {"pr_auc": 0.45, "recall": 0.10, "precision": 0.90, "false_positive_rate": 0.001}
    m_strong = {"pr_auc": 0.95, "recall": 0.92, "precision": 0.91, "false_positive_rate": 0.003}

    s_a = compute_operational_selection_score(m_low_recall, max_fpr_target=0.03, min_recall_target=0.80)
    s_b = compute_operational_selection_score(m_strong, max_fpr_target=0.03, min_recall_target=0.80)

    assert not s_a["meets_all_operational_gates"]
    assert s_b["meets_all_operational_gates"]
    assert s_b["operational_score"] > s_a["operational_score"]


def test_threshold_sweep_and_error_analysis() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.65, 0.3, 0.4, 0.85, 0.92, 0.78])
    df_split = pd.DataFrame(
        {
            "amount": [20.0, 35.0, 900.0, 45.0, 60.0, 1200.0, 3400.0, 500.0],
            "payment_method": ["credit_card"] * 4 + ["wire_transfer"] * 4,
            "is_new_device": [0, 0, 1, 0, 0, 1, 1, 1],
        }
    )
    sweep = evaluate_threshold_sweep(y_true, y_prob, thresholds=[0.35, 0.50, 0.80])
    assert len(sweep) == 3
    assert sweep[0]["recall"] >= sweep[2]["recall"]

    err = analyze_fp_and_fn_errors(df_split, y_true, y_prob, threshold=0.50, amount_col="amount")
    assert err["false_positives"]["count"] == 1
    assert err["false_positives"]["mean_amount"] == 900.0
    assert err["false_negatives"]["count"] == 1
    assert err["false_negatives"]["mean_amount"] == 60.0


def test_full_phase5_evaluation_on_trained_operational_models(tmp_path: Path) -> None:
    cfg = MLConfig()
    if not (cfg.models_dir / "trained" / "operational" / "preprocessing_pipeline.joblib").exists():
        import pytest

        pytest.skip("Phase 4 operational models not trained yet.")

    out_dir = tmp_path / "eval_reports"
    res = run_phase5_evaluation(
        dataset_type="operational",
        n_synthetic=20000,
        max_fpr_target=0.03,
        min_recall_target=0.85,
        output_dir=out_dir,
        config=cfg,
    )

    assert Path(res["report_md"]).exists()
    assert Path(res["performance_json"]).exists()
    assert Path(res["threshold_json"]).exists()
    assert Path(res["calibration_json"]).exists()
    assert len(res["charts"]) == 6
    for cp in res["charts"]:
        assert Path(cp).exists() and Path(cp).stat().st_size > 1000

    perf = json.loads(Path(res["performance_json"]).read_text(encoding="utf-8"))
    assert perf["selection_policy"]["split_used_for_selection"] == "validation"
    assert perf["selection_policy"]["untouched_final_eval_split"] == "test"
    assert len(perf["models"]) >= 6
    assert perf["champion_calibrated_test_metrics"]["pr_auc"] > 0.90
    assert perf["champion_calibrated_test_metrics"]["false_positive_rate"] <= 0.03
