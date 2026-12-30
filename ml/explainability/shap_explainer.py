"""SHAP Explainable AI service producing verified global and local transaction attributions."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap

FEATURE_HUMAN_LABELS: dict[str, str] = {
    "amount": "Transaction amount",
    "tx_amount_log": "Log-scaled transaction amount",
    "hour_of_day": "Hour of day (UTC)",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend transaction indicator",
    "is_night_tx": "Late-night / off-hours indicator",
    "hour_sin": "Cyclical time-of-day (sin)",
    "hour_cos": "Cyclical time-of-day (cos)",
    "has_customer_history": "Customer history availability",
    "prior_tx_count": "Prior customer transaction count",
    "amount_vs_customer_avg_ratio": "Unusual transaction amount vs customer average",
    "amount_zscore_customer": "Amount Z-score relative to customer baseline",
    "amount_exceeds_customer_max": "Transaction exceeds historical customer maximum",
    "tx_count_last_1h": "High transaction frequency (1-hour window)",
    "tx_count_last_24h": "Transaction frequency (24-hour window)",
    "time_since_last_tx_hours": "Time elapsed since previous transaction",
    "is_new_device": "Unfamiliar / new device usage",
    "is_new_location": "Unusual transaction location",
    "is_new_ip_prefix": "Unfamiliar IP network prefix",
    "is_unusual_hour": "Unusual transaction timing vs customer routine",
    "failed_attempts_last_24h": "Multiple recent failed transactions",
    "spending_velocity_ratio_7d_vs_30d": "Sudden spending behaviour change (7d vs 30d)",
    "is_international_ip_mismatch": "Cross-border location / home country mismatch",
    "payment_method": "Payment method risk profile",
    "merchant_category": "Merchant category profile",
    "device_type": "Device class / automation risk",
}


def _extract_positive_class_shap(
    raw_shap: Any, expected_val: Any
) -> tuple[np.ndarray, float]:
    """Normalize SHAP output across binary TreeExplainer/LinearExplainer variants."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3:
            # Shape (n_samples, n_features, 2) -> positive fraud class (index 1)
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]

    if isinstance(expected_val, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_val, dtype=np.float64).ravel()
        base = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base = float(expected_val)

    return arr, base


def compute_top_interactions(
    explainer: Any,
    X_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Compute top pairwise SHAP feature interactions on demand (TreeExplainer only)."""
    row_2d = np.asarray(X_row, dtype=np.float64).reshape(1, -1)
    if not hasattr(explainer, "shap_interaction_values"):
        return []
    try:
        raw_inter = explainer.shap_interaction_values(row_2d)
        if isinstance(raw_inter, list):
            mat = np.asarray(raw_inter[1] if len(raw_inter) > 1 else raw_inter[0], dtype=np.float64)
        else:
            mat = np.asarray(raw_inter, dtype=np.float64)
        if mat.ndim == 4:
            mat = mat[0, :, :, 1] if mat.shape[-1] > 1 else mat[0, :, :, 0]
        elif mat.ndim == 3:
            mat = mat[0]
        n = min(mat.shape[0], len(feature_names))
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                val = float(mat[i, j] + mat[j, i])
                pairs.append(
                    {
                        "feature_a": feature_names[i],
                        "feature_b": feature_names[j],
                        "interaction_value": round(val, 6),
                        "abs_interaction": round(abs(val), 6),
                    }
                )
        pairs.sort(key=lambda x: x["abs_interaction"], reverse=True)
        return pairs[:top_k]
    except Exception:
        return []


def build_shap_explainer(model: Any, background_X: np.ndarray) -> Any:
    """Create appropriate SHAP explainer for tree or linear models."""
    class_name = type(model).__name__.lower()
    if any(k in class_name for k in ("xgb", "lgbm", "randomforest", "forest", "tree", "boost")):
        return shap.TreeExplainer(model)
    if "logistic" in class_name or "linear" in class_name:
        bg = background_X[: min(200, len(background_X))]
        return shap.LinearExplainer(model, bg)
    bg = shap.kmeans(background_X, min(25, len(background_X)))
    return shap.KernelExplainer(model.predict_proba, bg)


def compute_global_shap_importance(
    explainer: Any,
    X_sample: np.ndarray,
    feature_names: list[str],
    max_samples: int = 400,
) -> list[dict[str, Any]]:
    """Compute real mean |SHAP| feature importance over evaluation samples."""
    subset = X_sample[: min(max_samples, len(X_sample))]
    raw_shap = explainer.shap_values(subset)
    shap_arr, _ = _extract_positive_class_shap(raw_shap, explainer.expected_value)
    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    mean_signed = np.mean(shap_arr, axis=0)

    items = []
    for idx, feat in enumerate(feature_names):
        items.append(
            {
                "feature": feat,
                "label": FEATURE_HUMAN_LABELS.get(feat, feat),
                "mean_abs_shap": round(float(mean_abs[idx]), 6),
                "mean_signed_shap": round(float(mean_signed[idx]), 6),
            }
        )
    items.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
    return items


def _infer_attribution_space(explainer: Any) -> str:
    model_cls = type(getattr(explainer, "model", None)).__name__.lower()
    if "randomforest" in model_cls or "tree" in model_cls:
        return "base_estimator_probability"
    return "base_estimator_log_odds"


EXPLANATION_LIMITATIONS: tuple[str, ...] = (
    "SHAP values explain the underlying base estimator output prior to Platt/isotonic probability calibration and prior to Isolation Forest blending in the 0-100 risk_score.",
    "TreeExplainer distributes credit across correlated features (e.g., amount, tx_amount_log, amount_vs_customer_avg_ratio) according to tree split paths; attributions reflect model behavior, not causal proof.",
    "When customer history is unavailable (has_customer_history=0), behavioral deviation features remain neutral (0) and explanations rely strictly on intrinsic transaction features.",
)


def explain_single_transaction(
    explainer: Any,
    X_row: np.ndarray,
    feature_names: list[str],
    raw_features: dict[str, Any],
    top_k: int = 6,
) -> dict[str, Any]:
    """
    Generate verified local SHAP contributions for one transaction.
    Summary bullets are strictly derived from positive SHAP attributions (> 0.015).
    """
    row_2d = np.asarray(X_row, dtype=np.float64).reshape(1, -1)
    raw_shap = explainer.shap_values(row_2d)
    shap_arr, base_val = _extract_positive_class_shap(raw_shap, explainer.expected_value)
    row_shap = shap_arr[0]

    contributions: list[dict[str, Any]] = []
    for idx, feat in enumerate(feature_names):
        val = float(row_shap[idx])
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_HUMAN_LABELS.get(feat, feat),
                "value": raw_features.get(feat),
                "shap_value": round(val, 6),
                "abs_shap": round(abs(val), 6),
                "direction": "risk_increasing" if val >= 0 else "risk_decreasing",
            }
        )

    positive = sorted(
        [c for c in contributions if c["shap_value"] > 0.0],
        key=lambda x: x["shap_value"],
        reverse=True,
    )
    negative = sorted(
        [c for c in contributions if c["shap_value"] < 0.0],
        key=lambda x: x["shap_value"],
    )
    top_factors = sorted(contributions, key=lambda x: x["abs_shap"], reverse=True)[:top_k]

    # Strictly ground human explanation in actual positive SHAP contributors
    risk_reasons: list[str] = []
    for factor in positive[:top_k]:
        if factor["shap_value"] >= 0.015:
            val_str = factor["value"]
            if isinstance(val_str, float):
                val_fmt = f"{val_str:.2f}"
            else:
                val_fmt = str(val_str)
            risk_reasons.append(
                f"{factor['label']} (value={val_fmt}, SHAP=+{factor['shap_value']:.3f})"
            )

    if not risk_reasons:
        mitigating = [
            f"{f['label']} (SHAP={f['shap_value']:.3f})" for f in negative[:3]
        ]
        summary = (
            "No strong positive fraud risk drivers detected by SHAP; "
            + (f"mitigated by {', '.join(mitigating)}." if mitigating else "signals align with normal baseline.")
        )
    else:
        summary = "Model risk score driven upward by: " + "; ".join(risk_reasons[:4]) + "."

    return {
        "base_value": round(base_val, 6),
        "shap_sum": round(float(np.sum(row_shap)), 6),
        "attribution_space": _infer_attribution_space(explainer),
        "top_risk_factors": top_factors,
        "positive_contributions": positive[:top_k],
        "negative_contributions": negative[:top_k],
        "all_contributions": sorted(contributions, key=lambda x: x["abs_shap"], reverse=True),
        "risk_reason_labels": [f["label"] for f in positive[:5] if f["shap_value"] >= 0.015],
        "explanation_summary": summary,
    }
