"""Production model monitoring engine: drift (PSI/KS + optional Evidently AI), distribution, and labeled recall/FPR."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.drift import compute_feature_drift, detect_concept_drift_page_hinkley
from ml.evaluation.metrics import compute_classification_metrics


_EVIDENTLY_CACHE: dict[str, Any] | None = None


def check_evidently_availability() -> dict[str, Any]:
    """
    Lightweight cached probe of Evidently AI availability using package metadata.
    Avoids blocking the FastAPI async event loop with a heavy multi-second import on every request.
    """
    global _EVIDENTLY_CACHE
    if _EVIDENTLY_CACHE is not None:
        return dict(_EVIDENTLY_CACHE)

    import importlib.metadata
    import importlib.util

    spec = importlib.util.find_spec("evidently")
    if spec is None:
        _EVIDENTLY_CACHE = {
            "available": False,
            "engine": "scipy_psi_ks_tvd_ph",
            "reason": (
                "Evidently AI is not installed; using lightweight SciPy KS, PSI, "
                "categorical TVD, and Page-Hinkley concept-drift monitor."
            ),
        }
        return dict(_EVIDENTLY_CACHE)

    try:
        ver = importlib.metadata.version("evidently")
    except Exception:
        ver = "installed"
    _EVIDENTLY_CACHE = {
        "available": True,
        "version": ver,
        "engine": "evidently_ai_available_scipy_fastpath",
        "note": (
            "Evidently package detected; live HTTP monitoring uses the low-latency "
            "SciPy PSI/KS/TVD + Page-Hinkley fastpath to keep 8 GB CPU requests responsive."
        ),
    }
    return dict(_EVIDENTLY_CACHE)


def _quantile_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None, "min": None, "p10": None, "p50": None, "p90": None, "p99": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.quantile(arr, 0.10)), 4),
        "p50": round(float(np.quantile(arr, 0.50)), 4),
        "p90": round(float(np.quantile(arr, 0.90)), 4),
        "p99": round(float(np.quantile(arr, 0.99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def compute_prediction_distribution(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute live prediction distribution across risk tiers, probabilities, and confidence."""
    if not predictions:
        return {
            "status": "EMPTY",
            "total_predictions": 0,
            "predicted_fraud_count": 0,
            "predicted_fraud_rate": None,
            "risk_category_counts": {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0},
            "prediction_result_counts": {"Genuine": 0, "Suspicious": 0, "Fraud": 0},
            "probability_summary": _quantile_summary([]),
            "risk_score_summary": _quantile_summary([]),
            "confidence_summary": _quantile_summary([]),
            "probability_histogram": [],
        }

    probs = [float(p["fraud_probability"]) for p in predictions]
    risks = [float(p["risk_score"]) for p in predictions]
    confs = [float(p["prediction_confidence"]) for p in predictions]

    tier_counts = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    outcome_counts = {"Genuine": 0, "Suspicious": 0, "Fraud": 0}
    fraud_cnt = 0
    for p in predictions:
        cat = str(p.get("risk_category", "Low Risk"))
        tier_counts[cat] = tier_counts.get(cat, 0) + 1
        is_f = bool(p.get("is_fraud_predicted", False))
        rs = float(p.get("risk_score", 0))
        if is_f:
            fraud_cnt += 1
            outcome_counts["Fraud"] += 1
        elif rs >= 30:
            outcome_counts["Suspicious"] += 1
        else:
            outcome_counts["Genuine"] += 1

    # 10 probability bins [0.0-0.1 ... 0.9-1.0]
    counts, edges = np.histogram(np.clip(probs, 0.0, 1.0), bins=np.linspace(0.0, 1.0, 11))
    n = max(len(probs), 1)
    hist_bins = [
        {
            "bin_label": f"{edges[i]:.1f}–{edges[i + 1]:.1f}",
            "count": int(counts[i]),
            "share": round(float(counts[i] / n), 4),
        }
        for i in range(len(counts))
    ]

    return {
        "status": "AVAILABLE",
        "total_predictions": len(predictions),
        "predicted_fraud_count": fraud_cnt,
        "predicted_fraud_rate": round(fraud_cnt / n, 5),
        "risk_category_counts": tier_counts,
        "prediction_result_counts": outcome_counts,
        "probability_summary": _quantile_summary(probs),
        "risk_score_summary": _quantile_summary(risks),
        "confidence_summary": _quantile_summary(confs),
        "probability_histogram": hist_bins,
    }


def compute_labeled_performance(
    labeled_records: list[dict[str, Any]],
    *,
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute live recall, precision, F1, false positive rate, and confusion matrix when
    ground-truth labels (`actual_is_fraud`) become available. Never fabricates metrics.
    """
    if not labeled_records:
        return {
            "status": "AWAITING_LABELS",
            "labeled_count": 0,
            "positive_labels": 0,
            "negative_labels": 0,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "false_positive_rate": None,
            "roc_auc": None,
            "pr_auc": None,
            "brier_score": None,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "degradation_detected": False,
            "degradation_reasons": [],
            "message": (
                "Awaiting verified post-transaction ground-truth fraud labels; "
                "recall and false positive rate cannot be computed until outcomes are recorded."
            ),
        }

    y_true = np.asarray([1 if bool(r["actual_is_fraud"]) else 0 for r in labeled_records], dtype=int)
    y_pred = np.asarray([1 if bool(r["is_fraud_predicted"]) else 0 for r in labeled_records], dtype=int)
    y_prob = np.asarray([float(r["fraud_probability"]) for r in labeled_records], dtype=np.float64)

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = round(tp / (tp + fp), 5) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 5) if n_pos > 0 else None
    fpr = round(fp / (fp + tn), 5) if n_neg > 0 else None
    f1 = (
        round((2 * precision * recall) / (precision + recall), 5)
        if (recall is not None and (precision + recall) > 0)
        else 0.0
    )
    brier = round(float(np.mean((y_prob - y_true) ** 2)), 5)

    roc_auc: float | None = None
    pr_auc: float | None = None
    if n_pos > 0 and n_neg > 0:
        full = compute_classification_metrics(y_true, y_prob)
        roc_auc = full["roc_auc"]
        pr_auc = full["pr_auc"]

    degradation_reasons: list[str] = []
    if recall is not None and n_pos >= 3:
        if recall < 0.70:
            degradation_reasons.append(
                f"Live fraud detection recall ({recall:.2%}) fell below 70.0% operational threshold."
            )
        elif baseline_metrics and baseline_metrics.get("recall"):
            base_rec = float(baseline_metrics["recall"])
            if base_rec - recall >= 0.15:
                degradation_reasons.append(
                    f"Recall dropped {base_rec - recall:.2%} below held-out baseline ({base_rec:.2%})."
                )
    if fpr is not None and n_neg >= 5 and fpr > 0.05:
        degradation_reasons.append(
            f"Live false positive rate ({fpr:.2%}) exceeded 5.0% threshold."
        )

    # Windowed labeled performance trends (chronological buckets showing Recall/FPR/Brier drift)
    windowed_trends: list[dict[str, Any]] = []
    if len(labeled_records) >= 6:
        bucket_size = max(len(labeled_records) // 4, 5)
        for start in range(0, len(labeled_records), bucket_size):
            chunk = labeled_records[start : start + bucket_size]
            if len(chunk) < 2:
                continue
            yt = np.asarray([1 if bool(r["actual_is_fraud"]) else 0 for r in chunk], dtype=int)
            yp = np.asarray([1 if bool(r["is_fraud_predicted"]) else 0 for r in chunk], dtype=int)
            prb = np.asarray([float(r["fraud_probability"]) for r in chunk], dtype=np.float64)
            w_tp = int(np.sum((yt == 1) & (yp == 1)))
            w_fp = int(np.sum((yt == 0) & (yp == 1)))
            w_fn = int(np.sum((yt == 1) & (yp == 0)))
            w_tn = int(np.sum((yt == 0) & (yp == 0)))
            windowed_trends.append(
                {
                    "window_index": len(windowed_trends) + 1,
                    "count": len(chunk),
                    "recall": round(w_tp / (w_tp + w_fn), 4) if (w_tp + w_fn) > 0 else None,
                    "false_positive_rate": round(w_fp / (w_fp + w_tn), 4) if (w_fp + w_tn) > 0 else None,
                    "brier_score": round(float(np.mean((prb - yt) ** 2)), 4),
                }
            )

    return {
        "status": "AVAILABLE",
        "labeled_count": len(labeled_records),
        "positive_labels": n_pos,
        "negative_labels": n_neg,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "windowed_trends": windowed_trends,
        "degradation_detected": len(degradation_reasons) > 0,
        "degradation_reasons": degradation_reasons,
        "message": (
            f"Computed across {len(labeled_records)} ground-truth labeled transactions "
            f"({n_pos} confirmed fraud, {n_neg} genuine)."
        ),
    }


class ModelMonitoringEngine:
    """Unified monitoring engine orchestrating drift, prediction distribution, and outcome metrics."""

    def evaluate_drift(
        self,
        reference_stats: dict[str, Any] | None,
        live_features_df: pd.DataFrame,
        *,
        reference_df: pd.DataFrame | None = None,
        min_samples: int = 15,
    ) -> dict[str, Any]:
        ev_info = check_evidently_availability()
        if not reference_stats:
            return {
                "status": "REFERENCE_UNAVAILABLE",
                "message": "Training reference statistics not found. Run ML training pipeline first.",
                "features": [],
                "drifted_features": [],
                "warning_features": [],
                "evidently": ev_info,
            }

        drift = compute_feature_drift(reference_stats, live_features_df, min_samples=min_samples)
        drift["evidently"] = ev_info
        return drift

    def evaluate_concept_drift(
        self,
        chronological_probabilities: list[float],
        chronological_errors: list[float] | None = None,
    ) -> dict[str, Any]:
        """Run Page-Hinkley concept drift checks over prediction stream and error residuals."""
        prob_drift = detect_concept_drift_page_hinkley(chronological_probabilities, delta=0.015, threshold=2.0)
        err_drift = (
            detect_concept_drift_page_hinkley(chronological_errors, delta=0.02, threshold=1.2)
            if chronological_errors
            else {"status": "AWAITING_LABELS", "drift_detected": False, "sample_count": 0}
        )
        return {
            "prediction_stream": prob_drift,
            "error_stream": err_drift,
            "concept_drift_detected": bool(prob_drift.get("drift_detected") or err_drift.get("drift_detected")),
        }

    @staticmethod
    def build_health_alerts(
        *,
        drift_report: dict[str, Any],
        latency_telemetry: dict[str, Any],
        api_error_telemetry: dict[str, Any],
        labeled_performance: dict[str, Any],
    ) -> list[dict[str, Any]]:
        alerts: list[dict[str, Any]] = []
        d_status = drift_report.get("status")
        if d_status == "DRIFT_DETECTED":
            alerts.append(
                {
                    "severity": "high",
                    "category": "feature_drift",
                    "title": "Significant Feature/Data Drift Detected",
                    "detail": (
                        f"Drifted features (PSI >= 0.25): {', '.join(drift_report.get('drifted_features', []))}. "
                        "Evaluate model performance and approve candidate retraining or rollback before promoting."
                    ),
                }
            )
        elif d_status == "WARNING":
            alerts.append(
                {
                    "severity": "medium",
                    "category": "feature_drift",
                    "title": "Moderate Feature Distribution Shift",
                    "detail": f"Warning features (PSI >= 0.10): {', '.join(drift_report.get('warning_features', []))}.",
                }
            )

        inf_p95 = (latency_telemetry.get("inference_latency_ms") or {}).get("p95_ms")
        if inf_p95 is not None and inf_p95 > 250.0:
            alerts.append(
                {
                    "severity": "medium",
                    "category": "prediction_latency",
                    "title": "Elevated ML Inference Latency",
                    "detail": f"P95 inference latency reached {inf_p95:.1f} ms (> 250 ms target).",
                }
            )

        err_rate = float(api_error_telemetry.get("api_5xx_rate") or 0.0)
        if err_rate > 0.01:
            alerts.append(
                {
                    "severity": "high",
                    "category": "api_errors",
                    "title": "Elevated Server Error Rate (5xx)",
                    "detail": f"5xx error rate is {err_rate * 100:.2f}% across recorded API requests.",
                }
            )

        if labeled_performance.get("degradation_detected"):
            alerts.append(
                {
                    "severity": "high",
                    "category": "model_performance",
                    "title": "Labeled Fraud Performance Degradation Detected",
                    "detail": " ".join(labeled_performance.get("degradation_reasons", [])),
                }
            )
        return alerts
