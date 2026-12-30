"""Central fraud detection engine combining ML, anomaly detection, behavioural profiling, scoring, and SHAP."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.explainability.counterfactuals import generate_counterfactuals
from ml.explainability.shap_explainer import explain_single_transaction
from ml.features.behavioural import (
    CustomerHistoryState,
    build_state_from_history,
    compute_behavioural_features_for_tx,
    ensure_utc,
)
from ml.inference.decision_engine import FraudDecisionEngine
from ml.inference.scoring import RiskScorer, classify_risk_category
from ml.mlops.integrity import verify_bundle_manifest


class ModelLoadError(RuntimeError):
    """Raised when the trained model bundle is missing or corrupted."""


__all__ = [
    "FraudInferenceEngine",
    "ModelLoadError",
    "classify_risk_category",
]


class FraudInferenceEngine:
    """Thread-safe central fraud detection engine orchestrating all 5 scoring subsystems."""

    def __init__(
        self,
        bundle_path: Path | None = None,
        config: MLConfig | None = None,
        scorer: RiskScorer | None = None,
    ) -> None:
        self.config = config or MLConfig()
        self.bundle_path = bundle_path or self.config.bundle_path
        self.scorer = scorer or RiskScorer(config=self.config)
        self._bundle: dict[str, Any] | None = None
        self._integrity_report: dict[str, Any] = {}
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._bundle is not None

    def get_integrity_report(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._integrity_report)

    def load(
        self,
        force_reload: bool = False,
        *,
        allow_missing_manifest: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self._bundle is not None and not force_reload:
                return self._bundle
            if not self.bundle_path.exists():
                raise FileNotFoundError(
                    f"Trained model bundle not found at '{self.bundle_path}'. "
                    "Run `python -m ml.training.train_pipeline` first."
                )
            try:
                integrity = verify_bundle_manifest(
                    self.bundle_path,
                    allow_missing_manifest=allow_missing_manifest,
                )
            except ValueError as exc:
                raise ModelLoadError(str(exc)) from exc
            try:
                loaded = joblib.load(self.bundle_path)
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to deserialize model bundle at '{self.bundle_path}': {exc}"
                ) from exc

            required_keys = {"calibrated_model", "feature_transformer", "shap_explainer", "feature_names"}
            missing_keys = required_keys - set(loaded.keys())
            if missing_keys:
                raise ModelLoadError(
                    f"Model bundle at '{self.bundle_path}' is missing required keys: {sorted(missing_keys)}"
                )
            self._bundle = loaded
            self._integrity_report = integrity
            return self._bundle

    def get_model_metadata(self) -> dict[str, Any]:
        bundle = self.load()
        return {
            "model_name": bundle["best_model_name"],
            "model_version": bundle["model_version"],
            "algorithm": bundle["algorithm"],
            "shadow_model_name": bundle.get("shadow_model_name"),
            "dataset_source": bundle["dataset_metadata"]["dataset_name"],
            "is_synthetic_training_data": bundle["dataset_metadata"]["is_synthetic"],
            "is_calibrated": bundle["is_calibrated"],
            "calibration_method": bundle["calibration_method"],
            "decision_threshold": bundle["decision_threshold"],
            "feature_names": bundle["feature_names"],
            "metrics": bundle["best_model_metrics"],
            "shadow_metrics": bundle.get("shadow_model_metrics"),
            "integrity": self._integrity_report,
            "trained_at": bundle["trained_at"],
        }

    def predict_transaction(
        self,
        transaction: dict[str, Any],
        customer_history: list[dict[str, Any]] | None = None,
        history_state: CustomerHistoryState | None = None,
        decision_threshold_override: float | None = None,
        *,
        skip_shap: bool = False,
        include_counterfactuals: bool = False,
        risk_band_overrides: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Score a single transaction combining ML, anomaly detection, behaviour, risk, decision, and SHAP."""
        t_start = time.perf_counter()
        bundle = self.load()
        if history_state is None and customer_history:
            tx_ts = ensure_utc(transaction["timestamp"])
            strict_prior = [
                rec for rec in customer_history if ensure_utc(rec["timestamp"]) < tx_ts
            ]
            if strict_prior:
                history_state = build_state_from_history(strict_prior)

        # 1. Causal Behavioural Feature Extraction
        features_dict, behavioural_report = compute_behavioural_features_for_tx(
            transaction, history_state
        )

        feature_df = pd.DataFrame([features_dict])
        X_transformed = bundle["feature_transformer"].transform(feature_df)

        # 2. Calibrated Supervised Probability (+ compact shadow challenger for disagreement)
        calibrated_model = bundle["calibrated_model"]
        fraud_prob = float(np.clip(calibrated_model.predict_proba(X_transformed)[0, 1], 0.0, 1.0))
        shadow_cal = bundle.get("shadow_calibrated_model")
        shadow_prob = (
            float(np.clip(shadow_cal.predict_proba(X_transformed)[0, 1], 0.0, 1.0))
            if shadow_cal is not None
            else None
        )

        # 3. Unsupervised Anomaly Detection Signal
        anomaly_model = bundle.get("anomaly_model")
        anomaly_bounds = bundle.get("anomaly_score_bounds", {"min": -0.3, "max": 0.3})
        if anomaly_model is not None:
            raw_normality = float(anomaly_model.decision_function(X_transformed)[0])
            raw_anomaly = -raw_normality
            lo = float(anomaly_bounds["min"])
            hi = float(anomaly_bounds["max"])
            denom = max(hi - lo, 1e-6)
            anomaly_score = float(np.clip((raw_anomaly - lo) / denom, 0.0, 1.0))
        else:
            anomaly_score = fraud_prob

        # 4. Risk Score (0-100), Uncertainty & Disagreement
        beh_score = int(behavioural_report.get("behavioural_risk_score", 0))
        risk_out = self.scorer.score(
            fraud_probability=fraud_prob,
            anomaly_score=anomaly_score,
            has_customer_history=behavioural_report["behavioural_analysis_available"],
            behavioural_risk_score=beh_score if behavioural_report["behavioural_analysis_available"] else None,
            shadow_probability=shadow_prob,
            shadow_model_name=bundle.get("shadow_model_name"),
        )

        # 5. Operational Decision Engine with Configurable Threshold & Risk Policy Bands
        default_thr = float(bundle["decision_threshold"])
        low_max = int(risk_band_overrides[0]) if risk_band_overrides else self.config.low_risk_max
        med_max = int(risk_band_overrides[1]) if risk_band_overrides else self.config.medium_risk_max
        if risk_band_overrides is not None:
            if risk_out["risk_score"] <= low_max:
                risk_out["risk_category"] = self.config.risk_labels["low"]
            elif risk_out["risk_score"] <= med_max:
                risk_out["risk_category"] = self.config.risk_labels["medium"]
            else:
                risk_out["risk_category"] = self.config.risk_labels["high"]
        decision_engine = FraudDecisionEngine(
            default_probability_threshold=default_thr,
            medium_risk_min=low_max + 1,
            high_risk_min=med_max + 1,
        )
        decision = decision_engine.decide(
            fraud_probability=fraud_prob,
            risk_score=risk_out["risk_score"],
            risk_category=risk_out["risk_category"],
            anomaly_score=anomaly_score,
            behavioural_deviations=behavioural_report["detected_deviations"],
            threshold_override=decision_threshold_override,
            behavioural_risk_score=beh_score,
            behavioural_risk_indicators=behavioural_report.get("risk_indicators"),
        )

        # 6. Verified SHAP Local Attribution (skippable for high-throughput batch scoring)
        if skip_shap:
            shap_explanation = {
                "base_value": 0.0,
                "shap_sum": 0.0,
                "attribution_space": "skipped_fast_path",
                "top_risk_factors": [],
                "positive_contributions": [],
                "negative_contributions": [],
                "all_contributions": [],
                "risk_reason_labels": [],
                "explanation_summary": "SHAP attribution skipped for fast batch scoring.",
            }
        else:
            shap_explanation = explain_single_transaction(
                explainer=bundle["shap_explainer"],
                X_row=X_transformed[0],
                feature_names=bundle["feature_names"],
                raw_features=features_dict,
            )

        counterfactuals = (
            generate_counterfactuals(
                calibrated_model=calibrated_model,
                feature_transformer=bundle["feature_transformer"],
                raw_features=features_dict,
                base_probability=fraud_prob,
                decision_threshold=decision["threshold_used"],
            )
            if include_counterfactuals
            else None
        )

        combined_reasons = list(shap_explanation["risk_reason_labels"])
        for dev in behavioural_report["detected_deviations"]:
            if dev not in combined_reasons:
                combined_reasons.append(dev)

        inference_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        return {
            "transaction_id": str(transaction["transaction_id"]),
            "customer_id": str(transaction["customer_id"]),
            "prediction_result": decision["prediction_result"],
            "fraud_probability": round(fraud_prob, 5),
            "is_probability_calibrated": bool(bundle["is_calibrated"]),
            "calibration_method": bundle["calibration_method"],
            "anomaly_score": round(anomaly_score, 5),
            "risk_score": risk_out["risk_score"],
            "risk_category": risk_out["risk_category"],
            "risk_score_is_calibrated_probability": risk_out["risk_score_is_calibrated_probability"],
            "risk_score_note": risk_out["risk_score_note"],
            "risk_score_components": risk_out["score_components"],
            "model_disagreement": risk_out["model_disagreement"],
            "uncertainty": risk_out["uncertainty"],
            "counterfactuals": counterfactuals,
            "is_fraud_predicted": decision["is_fraud_predicted"],
            "decision_threshold": decision["threshold_used"],
            "decision": decision,
            "prediction_confidence": risk_out["prediction_confidence"],
            "confidence_band": risk_out["confidence_band"],
            "model_name": bundle["best_model_name"],
            "model_version": bundle["model_version"],
            "inference_latency_ms": inference_latency_ms,
            "risk_factors": combined_reasons[:6],
            "explanation_summary": shap_explanation["explanation_summary"],
            "shap_explanation": shap_explanation,
            "behavioural_analysis": behavioural_report,
            "behavioural_risk_score": beh_score,
            "engineered_features": features_dict,
        }
