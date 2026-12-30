"""Unit & integration tests for Phase 4 6-Model Training, Temporal Validation, Timing & Reporting."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from ml.config import MLConfig
from ml.training.reporting import evaluate_temporal_expanding_validation
from ml.training.train_pipeline import run_training_pipeline


def test_temporal_expanding_validation_prevents_future_leakage() -> None:
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(10)
    n = 400
    y = (rng.random(n) < 0.15).astype(int)
    X = rng.normal(size=(n, 5))
    X[y == 1] += 2.0

    rep = evaluate_temporal_expanding_validation(
        LogisticRegression(max_iter=300, random_state=10),
        X,
        y,
        n_folds=3,
        is_supervised=True,
    )
    assert len(rep["folds"]) == 3
    assert rep["folds"][0]["train_size"] < rep["folds"][1]["train_size"]
    assert rep["mean_pr_auc"] > 0.7


def test_full_six_model_training_pipeline_saves_artifacts_timings_and_reports(tmp_path: Path) -> None:
    cfg = MLConfig(
        models_dir=tmp_path / "models",
        mlruns_dir=tmp_path / "mlruns",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}",
    )
    reports_dir = tmp_path / "reports"

    res = run_training_pipeline(
        dataset_type="operational",
        n_synthetic=2000,
        cv_folds=3,
        reports_dir=reports_dir,
        save_individual_models=True,
        config=cfg,
    )

    assert res["selection_criterion"] == "validation_pr_auc"
    model_names = {m["model_name"] for m in res["models"]}
    assert model_names == {
        "Logistic Regression",
        "Random Forest",
        "XGBoost",
        "LightGBM",
        "HistGradientBoosting",
        "Isolation Forest",
        "Local Outlier Factor",
    }
    assert (cfg.models_dir / "manifest.json").exists()
    assert (cfg.models_dir / "versions" / res["model_version"] / "sentinel_model_bundle.joblib").exists()
    assert (cfg.models_dir / "versions" / res["model_version"] / "manifest.json").exists()
    assert "dataset_fingerprint" in res["dataset_metadata"]
    assert res["shadow_model"] in {"LightGBM", "XGBoost", "Random Forest", "HistGradientBoosting"}

    for m in res["models"]:
        assert m["training_time_seconds"] > 0.0
        assert "algorithm" in m["model_config"]
        assert "best_params" in m["model_config"]
        tm = m["test_metrics"]
        for req_metric in (
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "pr_auc",
            "confusion_matrix",
            "false_positive_rate",
        ):
            assert req_metric in tm
        assert m["saved_artifact_path"] is not None
        loaded_model = joblib.load(m["saved_artifact_path"])
        assert loaded_model is not None

    # Verify saved preprocessing pipeline & operational champion bundle
    prep_path = cfg.models_dir / "trained" / "operational" / "preprocessing_pipeline.joblib"
    assert prep_path.exists()
    assert cfg.bundle_path.exists()
    assert cfg.comparison_path.exists()

    # Verify comparison Markdown report & PNG charts
    rep_md = Path(res["comparison_report"]["markdown_path"])
    assert rep_md.exists()
    assert "Precision" in rep_md.read_text(encoding="utf-8")
    for cp in res["comparison_report"]["chart_paths"]:
        assert Path(cp).exists() and Path(cp).stat().st_size > 1000
