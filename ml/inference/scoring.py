"""Dedicated fraud risk scoring and prediction confidence calculation module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ml.config import MLConfig

RISK_SCORE_DISCLAIMER = (
    "Composite operational risk index (0-100) blending calibrated fraud probability "
    "and unsupervised anomaly signal; NOT a calibrated probability."
)


def classify_risk_category(risk_score: int, config: MLConfig | None = None) -> str:
    """Map 0-100 risk score to Low (0-29), Medium (30-69), or High (70-100) Risk."""
    cfg = config or MLConfig()
    if risk_score <= cfg.low_risk_max:
        return cfg.risk_labels["low"]
    if risk_score <= cfg.medium_risk_max:
        return cfg.risk_labels["medium"]
    return cfg.risk_labels["high"]


def classify_confidence_band(confidence: float) -> str:
    if confidence >= 0.80:
        return "High Confidence"
    if confidence >= 0.55:
        return "Moderate Confidence"
    return "Low Confidence"


@dataclass(frozen=True)
class RiskScorer:
    """
    Computes composite 0-100 fraud risk scores and prediction confidence without
    conflating composite risk scores with calibrated probabilities.
    """

    supervised_weight: float = 0.85
    anomaly_weight: float = 0.15
    behavioural_weight_with_history: float = 0.15
    cold_start_confidence_factor: float = 0.78
    config: MLConfig = MLConfig()

    def score(
        self,
        fraud_probability: float,
        anomaly_score: float,
        has_customer_history: bool,
        behavioural_risk_score: float | None = None,
        shadow_probability: float | None = None,
        shadow_model_name: str | None = None,
    ) -> dict[str, Any]:
        prob = float(np.clip(fraud_probability, 0.0, 1.0))
        anom = float(np.clip(anomaly_score, 0.0, 1.0))

        use_beh = has_customer_history and behavioural_risk_score is not None
        if use_beh:
            beh_norm = float(np.clip(float(behavioural_risk_score) / 100.0, 0.0, 1.0))
            w_beh = self.behavioural_weight_with_history
            w_sup = 0.72
            w_anom = max(1.0 - w_sup - w_beh, 0.0)
            composite_signal = w_sup * prob + w_anom * anom + w_beh * beh_norm
        else:
            beh_norm = 0.0
            w_sup = self.supervised_weight
            w_anom = self.anomaly_weight
            w_beh = 0.0
            composite_signal = w_sup * prob + w_anom * anom

        risk_score = int(round(float(np.clip(composite_signal * 100.0, 0.0, 100.0))))
        risk_category = classify_risk_category(risk_score, self.config)

        # Supervised model disagreement & heuristic uncertainty band
        if shadow_probability is not None:
            sp = float(np.clip(shadow_probability, 0.0, 1.0))
            disagreement_gap = abs(prob - sp)
            disagreement_level = (
                "HIGH" if disagreement_gap >= 0.25 else ("MODERATE" if disagreement_gap >= 0.12 else "LOW")
            )
            half_width = max(0.03, disagreement_gap * 0.65)
            model_disagreement: dict[str, Any] = {
                "available": True,
                "shadow_model_name": shadow_model_name,
                "champion_probability": round(prob, 5),
                "shadow_probability": round(sp, 5),
                "absolute_difference": round(disagreement_gap, 5),
                "level": disagreement_level,
            }
        else:
            disagreement_gap = abs(prob - anom) * 0.5
            half_width = max(0.04, disagreement_gap * 0.5)
            model_disagreement = {
                "available": False,
                "shadow_model_name": None,
                "champion_probability": round(prob, 5),
                "shadow_probability": None,
                "absolute_difference": None,
                "level": "UNAVAILABLE",
            }
        if not has_customer_history:
            half_width = min(0.35, half_width + 0.06)
        uncertainty = {
            "method": "heuristic_disagreement_spread",
            "lower_bound": round(max(0.0, prob - half_width), 5),
            "upper_bound": round(min(1.0, prob + half_width), 5),
            "half_width": round(half_width, 5),
            "note": "Heuristic uncertainty band from champion/shadow disagreement and history availability (not formal conformal guarantee).",
        }

        # Confidence combines probability certainty margin, supervised/unsupervised agreement,
        # shadow agreement (when available), and causal customer history availability.
        margin = abs(2.0 * prob - 1.0)
        agreement = 1.0 - abs(prob - anom)
        shadow_pen = 0.0 if shadow_probability is None else min(disagreement_gap * 0.35, 0.25)
        hist_factor = 1.0 if has_customer_history else self.cold_start_confidence_factor
        confidence = round(
            float(np.clip(((0.65 * margin + 0.35 * agreement) - shadow_pen) * hist_factor, 0.15, 0.99)),
            4,
        )

        return {
            "risk_score": risk_score,
            "risk_category": risk_category,
            "risk_score_is_calibrated_probability": False,
            "risk_score_note": RISK_SCORE_DISCLAIMER,
            "prediction_confidence": confidence,
            "confidence_band": classify_confidence_band(confidence),
            "model_disagreement": model_disagreement,
            "uncertainty": uncertainty,
            "score_components": {
                "supervised_contribution": round(w_sup * prob * 100.0, 2),
                "anomaly_contribution": round(w_anom * anom * 100.0, 2),
                "behavioural_contribution": round(w_beh * beh_norm * 100.0, 2),
                "history_coverage_factor": hist_factor,
            },
        }
