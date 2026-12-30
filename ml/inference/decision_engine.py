"""Operational fraud decision engine enforcing configurable thresholds and human approval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def derive_decision_labels(
    is_fraud_predicted: bool,
    risk_score: int,
    medium_risk_min: int = 30,
) -> tuple[str, str, bool]:
    """Map model prediction and composite risk band to label, simulated action, and approval gate."""
    if is_fraud_predicted:
        return "Fraud", "RECOMMEND_SIMULATED_BLOCK", True
    if risk_score >= medium_risk_min:
        return "Suspicious", "FLAG_FOR_HUMAN_REVIEW", True
    return "Genuine", "APPROVE", False


@dataclass(frozen=True)
class FraudDecisionEngine:
    """
    Translates model probabilities, composite risk categories, and behavioural signals
    into operational simulation decisions with explicit human-in-the-loop safety gates.
    """

    default_probability_threshold: float = 0.50
    medium_risk_min: int = 30
    high_risk_min: int = 70

    def decide(
        self,
        *,
        fraud_probability: float,
        risk_score: int,
        risk_category: str,
        anomaly_score: float,
        behavioural_deviations: list[str],
        threshold_override: float | None = None,
        behavioural_risk_score: int = 0,
        behavioural_risk_indicators: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        thr = (
            float(threshold_override)
            if threshold_override is not None
            else float(self.default_probability_threshold)
        )
        is_prob_flagged = fraud_probability >= thr
        is_score_high = risk_score >= self.high_risk_min
        is_fraud_predicted = bool(is_prob_flagged or is_score_high)

        triggered_indicators = [
            name
            for name, info in (behavioural_risk_indicators or {}).items()
            if isinstance(info, dict) and info.get("triggered")
        ]

        triggered_policies: list[str] = []
        if is_prob_flagged:
            triggered_policies.append(
                f"Calibrated fraud probability ({fraud_probability:.2%}) >= threshold ({thr:.2%})"
            )
        if is_score_high:
            triggered_policies.append(f"Composite risk score ({risk_score}) >= {self.high_risk_min} (High Risk)")
        elif risk_score >= self.medium_risk_min:
            triggered_policies.append(
                f"Composite risk score ({risk_score}) in Medium Risk band ({self.medium_risk_min}-{self.high_risk_min - 1})"
            )
        if anomaly_score >= 0.85:
            triggered_policies.append(f"High unsupervised anomaly signal ({anomaly_score:.3f})")
        if behavioural_risk_score >= 60:
            triggered_policies.append(
                f"Elevated behavioural risk score ({behavioural_risk_score}/100)"
            )
        if triggered_indicators:
            triggered_policies.append(
                f"Triggered behavioural indicators: {', '.join(triggered_indicators)}"
            )
        elif behavioural_deviations:
            triggered_policies.append(f"{len(behavioural_deviations)} behavioural deviation(s) detected")

        decision_label, recommended_action, requires_human = derive_decision_labels(
            is_fraud_predicted=is_fraud_predicted,
            risk_score=risk_score,
            medium_risk_min=self.medium_risk_min,
        )

        return {
            "prediction_result": decision_label,
            "is_fraud_predicted": is_fraud_predicted,
            "recommended_action": recommended_action,
            "requires_human_approval": requires_human,
            "auto_block_executed": False,  # Always simulation-only; never blocks without explicit approval
            "threshold_used": round(thr, 5),
            "risk_category": risk_category,
            "behavioural_risk_score": int(behavioural_risk_score),
            "triggered_behavioural_indicators": triggered_indicators,
            "triggered_policies": triggered_policies,
        }
