"""CPU-friendly hypothetical counterfactual explanations (strictly non-evasive & labeled)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

COUNTERFACTUAL_DISCLAIMER = (
    "HYPOTHETICAL ONLY: Illustrates how model sensitivity responds to lower-risk transaction "
    "characteristics. Never alter real transaction data to evade fraud controls."
)


def generate_counterfactuals(
    *,
    calibrated_model: Any,
    feature_transformer: Any,
    raw_features: dict[str, Any],
    base_probability: float,
    decision_threshold: float,
    max_suggestions: int = 3,
) -> dict[str, Any]:
    """
    Search constrained, interpretable single- and dual-factor perturbations strictly on mutable
    illustrative attributes to explain what would reduce predicted risk below threshold.
    """
    base_prob = float(np.clip(base_probability, 0.0, 1.0))
    if base_prob < max(decision_threshold, 0.15):
        return {
            "available": True,
            "hypothetical": True,
            "disclaimer": COUNTERFACTUAL_DISCLAIMER,
            "base_probability": round(base_prob, 5),
            "decision_threshold": round(float(decision_threshold), 5),
            "already_below_threshold": True,
            "scenarios": [],
        }

    candidates: list[tuple[str, dict[str, Any]]] = []
    amt = float(raw_features.get("amount") or 0.0)
    avg_ratio = float(raw_features.get("amount_vs_customer_avg_ratio") or 1.0)

    if amt > 50.0:
        for frac, label in ((0.5, "50% lower amount"), (0.25, "75% lower amount")):
            new_amt = round(amt * frac, 2)
            upd = {
                "amount": new_amt,
                "tx_amount_log": float(np.log1p(new_amt)),
                "amount_vs_customer_avg_ratio": max(round(avg_ratio * frac, 4), 0.1),
                "amount_zscore_customer": min(float(raw_features.get("amount_zscore_customer") or 0.0) * frac, 2.0),
                "amount_exceeds_customer_max": 0,
            }
            candidates.append((f"Transaction amount reduced to ${new_amt:,.2f} ({label})", upd))

    if int(raw_features.get("is_new_device") or 0) == 1:
        candidates.append(
            ("Using a previously recognized customer device", {"is_new_device": 0, "device_type": "mobile"})
        )
    if int(raw_features.get("is_new_location") or 0) == 1 or int(raw_features.get("is_international_ip_mismatch") or 0) == 1:
        candidates.append(
            (
                "Originating from customer's usual domestic location & IP",
                {"is_new_location": 0, "is_new_ip_prefix": 0, "is_international_ip_mismatch": 0},
            )
        )
    if int(raw_features.get("tx_count_last_1h") or 0) >= 2:
        candidates.append(
            ("Normal transaction cadence (no 1-hour burst)", {"tx_count_last_1h": 0, "tx_count_last_24h": 1})
        )
    if int(raw_features.get("failed_attempts_last_24h") or 0) >= 1:
        candidates.append(
            ("No recent failed authorization attempts", {"failed_attempts_last_24h": 0})
        )
    if int(raw_features.get("is_unusual_hour") or 0) == 1:
        candidates.append(
            ("Occurring during typical daytime hours (12:00 UTC)", {"is_unusual_hour": 0, "is_night_tx": 0, "hour_of_day": 12})
        )

    # Add 1 combined scenario (familiar device + usual location + moderate amount)
    if amt > 50.0 and (
        int(raw_features.get("is_new_device") or 0) == 1
        or int(raw_features.get("is_new_location") or 0) == 1
        or int(raw_features.get("failed_attempts_last_24h") or 0) >= 1
    ):
        new_amt = round(amt * 0.25, 2)
        candidates.append(
            (
                f"Combined baseline profile (amount ${new_amt:,.2f}, known device/location, 0 failed attempts)",
                {
                    "amount": new_amt,
                    "tx_amount_log": float(np.log1p(new_amt)),
                    "amount_vs_customer_avg_ratio": 1.0,
                    "amount_zscore_customer": 0.0,
                    "amount_exceeds_customer_max": 0,
                    "is_new_device": 0,
                    "is_new_location": 0,
                    "is_new_ip_prefix": 0,
                    "is_international_ip_mismatch": 0,
                    "failed_attempts_last_24h": 0,
                    "tx_count_last_1h": 0,
                },
            )
        )

    if not candidates:
        return {
            "available": True,
            "hypothetical": True,
            "disclaimer": COUNTERFACTUAL_DISCLAIMER,
            "base_probability": round(base_prob, 5),
            "decision_threshold": round(float(decision_threshold), 5),
            "already_below_threshold": False,
            "scenarios": [],
        }

    # Batch-score all perturbation rows in a single transform + predict_proba call (CPU fast!)
    rows = [{**raw_features, **upd} for _, upd in candidates]
    X_batch = feature_transformer.transform(pd.DataFrame(rows))
    probs = np.clip(np.asarray(calibrated_model.predict_proba(X_batch)[:, 1], dtype=np.float64), 0.0, 1.0)

    scenarios = []
    for (desc, upd), new_p in zip(candidates, probs):
        delta = base_prob - float(new_p)
        if delta > 0.005:
            scenarios.append(
                {
                    "change_summary": desc,
                    "hypothetical_fields": sorted(upd.keys()),
                    "original_probability": round(base_prob, 5),
                    "hypothetical_probability": round(float(new_p), 5),
                    "risk_reduction": round(delta, 5),
                    "crosses_below_threshold": bool(float(new_p) < decision_threshold),
                    "hypothetical": True,
                }
            )
    scenarios.sort(key=lambda s: s["risk_reduction"], reverse=True)
    return {
        "available": True,
        "hypothetical": True,
        "disclaimer": COUNTERFACTUAL_DISCLAIMER,
        "base_probability": round(base_prob, 5),
        "decision_threshold": round(float(decision_threshold), 5),
        "already_below_threshold": False,
        "scenarios": scenarios[:max_suggestions],
    }
