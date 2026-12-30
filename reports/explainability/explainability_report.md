# SentinelAI Phase 6 — Explainable AI (SHAP) Report

- **Model:** `Random Forest` (`v20261218.091119`)
- **Explainer Type:** `TreeExplainer` (CPU-friendly)

## 1. Major Global Fraud Risk Factors (Mean |SHAP|)

| Rank | Feature | Human Label | Mean |SHAP| | Mean Signed SHAP |
| ---: | :--- | :--- | ---: | ---: |
| 1 | `is_international_ip_mismatch` | Cross-border location / home country mismatch | 0.11948 | -0.10599 |
| 2 | `merchant_category` | Merchant category profile | 0.08770 | -0.07156 |
| 3 | `amount_vs_customer_avg_ratio` | Unusual transaction amount vs customer average | 0.06420 | -0.05937 |
| 4 | `amount` | Transaction amount | 0.04304 | -0.03795 |
| 5 | `tx_amount_log` | Log-scaled transaction amount | 0.04161 | -0.03720 |
| 6 | `amount_zscore_customer` | Amount Z-score relative to customer baseline | 0.04014 | -0.03696 |
| 7 | `is_unusual_hour` | Unusual transaction timing vs customer routine | 0.01918 | -0.01266 |
| 8 | `time_since_last_tx_hours` | Time elapsed since previous transaction | 0.01909 | -0.01785 |
| 9 | `is_new_location` | Unusual transaction location | 0.01862 | -0.01380 |
| 10 | `spending_velocity_ratio_7d_vs_30d` | Sudden spending behaviour change (7d vs 30d) | 0.01253 | -0.01253 |
| 11 | `payment_method` | Payment method risk profile | 0.01251 | -0.01221 |
| 12 | `hour_cos` | Cyclical time-of-day (cos) | 0.01042 | -0.01026 |

## 2. Individual Transaction Explanations

### Highest Risk Case (Probability: `99.99%`)
- **Summary:** Model risk score driven upward by: Unusual transaction amount vs customer average (value=7.85, SHAP=+0.112); Cross-border location / home country mismatch (value=1, SHAP=+0.107); Transaction amount (value=1334.50, SHAP=+0.068); Log-scaled transaction amount (value=7.20, SHAP=+0.063).

### Lowest Risk Case (Probability: `0.00%`)
- **Summary:** No strong positive fraud risk drivers detected by SHAP; mitigated by Merchant category profile (SHAP=-0.114), Cross-border location / home country mismatch (SHAP=-0.103), Unusual transaction amount vs customer average (SHAP=-0.058).

## 3. Methodological Limitations

- SHAP values explain the underlying base estimator output prior to Platt/isotonic probability calibration and prior to Isolation Forest blending in the 0-100 risk_score.
- TreeExplainer distributes credit across correlated features (e.g., amount, tx_amount_log, amount_vs_customer_avg_ratio) according to tree split paths; attributions reflect model behavior, not causal proof.
- When customer history is unavailable (has_customer_history=0), behavioral deviation features remain neutral (0) and explanations rely strictly on intrinsic transaction features.

## 4. Generated Visualizations

![shap_summary_beeswarm.png](shap_summary_beeswarm.png)
![shap_global_importance.png](shap_global_importance.png)
![shap_waterfall_highest_risk_case.png](shap_waterfall_highest_risk_case.png)
![shap_contributions_highest_risk_case.png](shap_contributions_highest_risk_case.png)
![shap_waterfall_lowest_risk_case.png](shap_waterfall_lowest_risk_case.png)
![shap_contributions_lowest_risk_case.png](shap_contributions_lowest_risk_case.png)