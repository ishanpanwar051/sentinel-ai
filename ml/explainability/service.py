"""Reusable SHAP Explainability Service uniting inference, local/global attribution, and charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.explainability.shap_explainer import (
    EXPLANATION_LIMITATIONS,
    compute_global_shap_importance,
    explain_single_transaction,
)
from ml.explainability.visualizations import (
    save_feature_contribution_chart,
    save_shap_summary_plots,
    save_shap_waterfall_plot,
)
from ml.inference.risk_engine import FraudInferenceEngine


class SHAPExplanationService:
    """Reusable CPU-friendly service combining model predictions with verified SHAP explanations."""

    def __init__(
        self,
        engine: FraudInferenceEngine | None = None,
        config: MLConfig | None = None,
    ) -> None:
        self.config = config or MLConfig()
        self.engine = engine or FraudInferenceEngine(config=self.config)

    def explain_prediction(
        self,
        transaction: dict[str, Any],
        customer_history: list[dict[str, Any]] | None = None,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Score a transaction and return unified prediction + SHAP explanation payload."""
        pred = self.engine.predict_transaction(
            transaction=transaction,
            customer_history=customer_history,
        )
        shap_exp = pred["shap_explanation"]
        return {
            "transaction_id": pred["transaction_id"],
            "customer_id": pred["customer_id"],
            "prediction_result": "Fraud" if pred["is_fraud_predicted"] else "Genuine",
            "is_fraud_predicted": pred["is_fraud_predicted"],
            "fraud_probability": pred["fraud_probability"],
            "is_probability_calibrated": pred["is_probability_calibrated"],
            "risk_score": pred["risk_score"],
            "risk_category": pred["risk_category"],
            "prediction_confidence": pred["prediction_confidence"],
            "top_contributing_features": shap_exp["top_risk_factors"][:top_k],
            "positive_contributions": shap_exp["positive_contributions"][:top_k],
            "negative_contributions": shap_exp["negative_contributions"][:top_k],
            "feature_contribution_values": {
                item["feature"]: item["shap_value"]
                for item in shap_exp["all_contributions"]
            },
            "explanation_summary": shap_exp["explanation_summary"],
            "attribution_space": shap_exp["attribution_space"],
            "limitations": list(EXPLANATION_LIMITATIONS),
            "shap_explanation": shap_exp,
            "behavioural_analysis": pred["behavioural_analysis"],
            "engineered_features": pred["engineered_features"],
        }

    def explain_batch(
        self,
        transactions: list[dict[str, Any]],
        customer_histories: dict[str, list[dict[str, Any]]] | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        histories = customer_histories or {}
        return [
            self.explain_prediction(
                tx,
                customer_history=histories.get(str(tx["customer_id"])),
                top_k=top_k,
            )
            for tx in transactions
        ]

    def get_global_importance(
        self,
        X_sample: np.ndarray | None = None,
        max_samples: int = 300,
    ) -> dict[str, Any]:
        bundle = self.engine.load()
        if X_sample is not None:
            items = compute_global_shap_importance(
                bundle["shap_explainer"],
                X_sample,
                bundle["feature_names"],
                max_samples=max_samples,
            )
        else:
            import json

            if self.config.global_shap_path.exists():
                items = json.loads(self.config.global_shap_path.read_text(encoding="utf-8"))
            else:
                items = []
        return {
            "model_name": bundle["best_model_name"],
            "model_version": bundle["model_version"],
            "major_fraud_risk_factors": items[:8],
            "all_features": items,
            "limitations": list(EXPLANATION_LIMITATIONS),
        }

    def generate_explanation_artifacts(
        self,
        X_eval: np.ndarray,
        raw_df_sample: pd.DataFrame,
        output_dir: Path,
        max_summary_samples: int = 300,
    ) -> dict[str, Any]:
        """Generate summary plots, waterfall plots (fraud & genuine cases), and contribution charts."""
        bundle = self.engine.load()
        explainer = bundle["shap_explainer"]
        feature_names = bundle["feature_names"]
        cal_model = bundle["calibrated_model"]

        summary_charts = save_shap_summary_plots(
            explainer,
            X_eval,
            feature_names,
            output_dir=output_dir,
            max_samples=max_summary_samples,
        )

        probs = np.asarray(cal_model.predict_proba(X_eval)[:, 1], dtype=np.float64)
        fraud_idx = int(np.argmax(probs))
        genuine_idx = int(np.argmin(probs))

        charts = list(summary_charts)
        local_cases: dict[str, Any] = {}

        for tag, idx, label in (
            ("highest_risk_case", fraud_idx, "Highest-Risk Transaction"),
            ("lowest_risk_case", genuine_idx, "Lowest-Risk Genuine Transaction"),
        ):
            raw_dict = raw_df_sample.iloc[idx].to_dict()
            exp = explain_single_transaction(
                explainer,
                X_eval[idx],
                feature_names,
                raw_dict,
            )
            wf_path = save_shap_waterfall_plot(
                explainer,
                X_eval[idx],
                feature_names,
                raw_dict,
                output_path=output_dir / f"shap_waterfall_{tag}.png",
                title=f"SHAP Waterfall — {label} (p={probs[idx]:.2%})",
            )
            contrib_path = save_feature_contribution_chart(
                exp,
                output_path=output_dir / f"shap_contributions_{tag}.png",
                title=f"Feature Contributions — {label} (p={probs[idx]:.2%})",
            )
            charts.extend([wf_path, contrib_path])
            local_cases[tag] = {
                "predicted_probability": round(float(probs[idx]), 5),
                "explanation_summary": exp["explanation_summary"],
                "top_risk_factors": exp["top_risk_factors"],
                "waterfall_chart": wf_path,
                "contribution_chart": contrib_path,
            }

        global_imp = compute_global_shap_importance(
            explainer, X_eval, feature_names, max_samples=max_summary_samples
        )
        return {
            "global_importance": global_imp,
            "local_cases": local_cases,
            "chart_paths": charts,
            "limitations": list(EXPLANATION_LIMITATIONS),
        }
