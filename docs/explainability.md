# SentinelAI Explainable AI (SHAP) Architecture & Limitations

## Overview

SentinelAI integrates **SHAP (SHapley Additive exPlanations)** directly into offline model diagnostics and real-time FastAPI transaction scoring via `SHAPExplanationService` (`ml/explainability/service.py`).

## CPU-Friendly Explainer Strategy

- **Tree Models (`RandomForest`, `XGBoost`, `LightGBM`):** Uses `shap.TreeExplainer`, computing exact polynomial-time tree-path Shapley attributions on CPU without requiring GPUs or slow perturbation sampling.
- **Linear Models (`LogisticRegression`):** Uses `shap.LinearExplainer` with a compact background sample (`<= 200` training rows).
- **Fallback Models:** Caps background centroids (`shap.kmeans <= 25`) when `KernelExplainer` is required.

## Prediction & Explanation Contract

Every scored transaction returns:
- `prediction_result` / `is_fraud_predicted`
- `fraud_probability` (calibrated) and `risk_score` (`0–100`)
- `top_risk_factors`, `positive_contributions` (risk-increasing), `negative_contributions` (risk-decreasing), and `all_contributions` (`SHAPExplanationResponse`)
- `explanation_summary` generated strictly from features with actual positive SHAP impact (`>= 0.015`) or negative mitigating attributions—never fabricated outside model outputs.

## Limitations of SHAP Explanations

1. **Base Estimator vs. Post-Calibration & Composite Risk Score:** `TreeExplainer` attributes the output of the underlying fitted base classifier (`base_estimator_probability` or `base_estimator_log_odds`) *before* Platt/isotonic probability calibration and *before* blending with the `IsolationForest` anomaly score (`0.85 * prob + 0.15 * anomaly`).
2. **Correlated Features:** Related engineered features (e.g., `amount`, `tx_amount_log`, `amount_vs_customer_avg_ratio`) split attribution mass across tree splits; individual feature SHAP values should be interpreted alongside correlated peers.
3. **Associative, Not Causal Proof:** SHAP quantifies how a trained model uses inputs to move its prediction relative to the baseline expected value—high attribution is a diagnostic decision aid for human analysts, not standalone causal evidence of crime.
4. **Cold-Start Customers:** When `has_customer_history == 0`, behavioural deviation indicators stay neutral (`0`), so explanations reflect intrinsic transaction properties (amount, payment method, merchant category, device class, timing) rather than historical behaviour.
