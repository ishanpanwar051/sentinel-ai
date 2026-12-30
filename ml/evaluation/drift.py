"""Data drift monitoring using Population Stability Index (PSI) and Kolmogorov-Smirnov test."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def build_reference_stats(df: pd.DataFrame, numeric_features: list[str], n_bins: int = 10) -> dict[str, Any]:
    """Build reference distribution histograms and sample quantiles from training data."""
    stats: dict[str, Any] = {"n_reference_rows": int(len(df)), "features": {}}
    for col in numeric_features:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(series) < 20:
            continue
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(series, quantiles)
        edges = np.unique(edges)
        n_unique = int(len(np.unique(series)))
        if n_unique <= 12 or len(edges) < 4:
            # Discrete or low-cardinality column: store value proportions + unseen bucket
            vals, counts = np.unique(series, return_counts=True)
            probs = (counts / len(series)).tolist()
            stats["features"][col] = {
                "kind": "discrete",
                "values": [float(v) for v in vals],
                "expected_probs": [float(p) for p in probs],
                "mean": float(np.mean(series)),
                "std": float(np.std(series)),
                "sample_quantiles": [float(v) for v in np.quantile(series, np.linspace(0, 1, 101))],
            }
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
            counts, _ = np.histogram(series, bins=edges)
            probs = (counts / max(len(series), 1)).tolist()
            finite_edges = [
                None if np.isinf(e) else float(e) for e in edges
            ]
            stats["features"][col] = {
                "kind": "continuous",
                "bin_edges": finite_edges,
                "expected_probs": [float(p) for p in probs],
                "mean": float(np.mean(series)),
                "std": float(np.std(series)),
                "sample_quantiles": [float(v) for v in np.quantile(series, np.linspace(0, 1, 101))],
            }
    return stats


def compute_feature_drift(
    reference_stats: dict[str, Any],
    live_df: pd.DataFrame,
    min_samples: int = 15,
) -> dict[str, Any]:
    """Compute PSI and KS drift statistics comparing live inference window vs training baseline."""
    if live_df.empty or len(live_df) < min_samples:
        return {
            "status": "INSUFFICIENT_DATA",
            "live_sample_count": int(len(live_df)),
            "min_samples_required": min_samples,
            "drifted_features": [],
            "features": [],
            "message": f"Need at least {min_samples} live transactions to evaluate statistical data drift (currently {len(live_df)}).",
        }

    feature_reports: list[dict[str, Any]] = []
    drifted: list[str] = []
    warnings: list[str] = []
    eps = 1e-4

    for col, ref in reference_stats.get("features", {}).items():
        if col not in live_df.columns:
            continue
        live_vals = pd.to_numeric(live_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(live_vals) < min_samples:
            continue

        if ref["kind"] == "continuous":
            raw_edges = ref["bin_edges"]
            edges = np.array(
                [
                    (-np.inf if i == 0 else np.inf) if e is None else float(e)
                    for i, e in enumerate(raw_edges)
                ],
                dtype=np.float64,
            )
            actual_counts, _ = np.histogram(live_vals, bins=edges)
            actual_probs = np.clip(actual_counts / len(live_vals), eps, 1.0)
            expected_probs = np.clip(np.asarray(ref["expected_probs"], dtype=np.float64), eps, 1.0)
        else:
            ref_vals = ref["values"]
            expected_probs = np.clip(
                np.asarray(ref["expected_probs"] + [0.0], dtype=np.float64), eps, 1.0
            )
            in_ref = np.isin(live_vals, ref_vals)
            actual_probs_list = [
                float(np.mean(live_vals == v)) for v in ref_vals
            ] + [float(np.mean(~in_ref))]
            actual_probs = np.clip(np.asarray(actual_probs_list, dtype=np.float64), eps, 1.0)

        psi = float(np.sum((actual_probs - expected_probs) * np.log(actual_probs / expected_probs)))
        ref_sample = np.asarray(ref["sample_quantiles"], dtype=np.float64)
        ks_res = ks_2samp(ref_sample, live_vals)

        if psi >= 0.25:
            status = "DRIFT_DETECTED"
            drifted.append(col)
        elif psi >= 0.10:
            status = "WARNING"
            warnings.append(col)
        else:
            status = "OK"

        feature_reports.append(
            {
                "feature": col,
                "psi": round(psi, 5),
                "ks_statistic": round(float(ks_res.statistic), 5),
                "ks_p_value": round(float(ks_res.pvalue), 5),
                "ref_mean": round(float(ref["mean"]), 4),
                "live_mean": round(float(np.mean(live_vals)), 4),
                "status": status,
            }
        )

    feature_reports.sort(key=lambda r: r["psi"], reverse=True)

    # Categorical drift (Total Variation Distance + PSI) when reference proportions exist
    cat_reports: list[dict[str, Any]] = []
    for col, ref_props in reference_stats.get("categorical_features", {}).items():
        if col not in live_df.columns or not ref_props:
            continue
        series = live_df[col].fillna("unknown").astype(str)
        if len(series) < min_samples:
            continue
        live_vc = series.value_counts(normalize=True).to_dict()
        cats = sorted(set(ref_props.keys()) | set(live_vc.keys()))
        exp_arr = np.clip(np.array([float(ref_props.get(c, 0.0)) for c in cats], dtype=np.float64), eps, 1.0)
        act_arr = np.clip(np.array([float(live_vc.get(c, 0.0)) for c in cats], dtype=np.float64), eps, 1.0)
        psi_cat = float(np.sum((act_arr - exp_arr) * np.log(act_arr / exp_arr)))
        tvd = float(0.5 * np.sum(np.abs(act_arr - exp_arr)))
        if psi_cat >= 0.25 or tvd >= 0.25:
            c_status = "DRIFT_DETECTED"
            drifted.append(col)
        elif psi_cat >= 0.10 or tvd >= 0.15:
            c_status = "WARNING"
            warnings.append(col)
        else:
            c_status = "OK"
        cat_reports.append(
            {
                "feature": col,
                "psi": round(psi_cat, 5),
                "tvd": round(tvd, 5),
                "status": c_status,
                "kind": "categorical",
            }
        )

    overall = "DRIFT_DETECTED" if drifted else ("WARNING" if warnings else "OK")
    return {
        "status": overall,
        "live_sample_count": int(len(live_df)),
        "drifted_features": drifted,
        "warning_features": warnings,
        "features": feature_reports,
        "categorical_features": cat_reports,
        "message": (
            f"Evaluated {len(feature_reports)} numeric & {len(cat_reports)} categorical features on "
            f"{len(live_df)} live transactions. {len(drifted)} drifted, {len(warnings)} warning."
        ),
    }


def detect_concept_drift_page_hinkley(
    values: list[float],
    *,
    delta: float = 0.01,
    threshold: float = 1.5,
    min_samples: int = 20,
) -> dict[str, Any]:
    """
    Lightweight streaming Page-Hinkley concept-drift detector over chronological
    prediction scores or binary error residuals.
    """
    if len(values) < min_samples:
        return {
            "status": "INSUFFICIENT_DATA",
            "drift_detected": False,
            "sample_count": len(values),
            "min_samples_required": min_samples,
            "max_statistic": 0.0,
            "drift_index": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    mean = 0.0
    m_sum = 0.0
    m_min = 0.0
    max_ph = 0.0
    drift_idx: int | None = None
    for i, x in enumerate(arr, 1):
        mean = mean + (float(x) - mean) / i
        m_sum += float(x) - mean - delta
        m_min = min(m_min, m_sum)
        ph = m_sum - m_min
        if ph > max_ph:
            max_ph = ph
        if ph > threshold and drift_idx is None:
            drift_idx = i - 1
    return {
        "status": "CONCEPT_DRIFT_DETECTED" if drift_idx is not None else "OK",
        "drift_detected": drift_idx is not None,
        "sample_count": len(values),
        "min_samples_required": min_samples,
        "max_statistic": round(float(max_ph), 5),
        "threshold": threshold,
        "drift_index": drift_idx,
    }
