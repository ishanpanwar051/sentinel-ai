# SentinelAI Model Training & Comparison Report

- **Generated At:** `2026-12-25T11:52:43.380136+00:00`
- **Dataset:** `operational_transactions_demo` (`SYNTHETIC DEMO DATASET`)
- **Split Sizes (Chronological):** `{'train': 12000, 'validation': 4000, 'validation_select': 2000, 'validation_cal': 2000, 'test': 4000}`
- **Selection Criterion:** `validation_pr_auc` (never plain accuracy)
- **Selected Champion:** **XGBoost** (`v20261225.115243`, Calibrated via `sigmoid`)

## 1. Held-Out Test Set Model Comparison

| Model | Family | Strategy | PR-AUC | ROC-AUC | F1 | Precision | Recall | FPR | Train Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | supervised | Class Weighting | 0.98355 | 0.99866 | 0.95406 | 0.97826 | 0.93103 | 0.00078 | 33.92 |
| XGBoost | supervised | Class Weighting | 0.98149 | 0.99799 | 0.95172 | 0.95172 | 0.95172 | 0.00182 | 12.52 |
| LightGBM | supervised | Class Weighting | 0.98066 | 0.99652 | 0.94845 | 0.94521 | 0.95172 | 0.00208 | 9.06 |
| HistGradientBoosting | supervised | Class Weighting | 0.97126 | 0.99715 | 0.94118 | 0.94444 | 0.93793 | 0.00208 | 21.15 |
| Logistic Regression | supervised | SMOTE | 0.97112 | 0.99841 | 0.90972 | 0.91608 | 0.90345 | 0.00311 | 3.41 |
| Isolation Forest | unsupervised | Novelty / Anomaly Detection | 0.91378 | 0.99368 | 0.82129 | 0.91525 | 0.74483 | 0.00259 | 5.00 |
| Local Outlier Factor | unsupervised | Novelty / Anomaly Detection | 0.28633 | 0.83731 | 0.23898 | 0.14365 | 0.71034 | 0.15927 | 0.85 |

## 2. Confusion Matrices & Temporal Out-of-Time Validation

- **Logistic Regression**: TN=3843, FP=12, FN=14, TP=131 | Temporal Mean PR-AUC=`0.9239`, Temporal Mean F1=`0.89042`
- **Random Forest**: TN=3852, FP=3, FN=10, TP=135 | Temporal Mean PR-AUC=`0.96779`, Temporal Mean F1=`0.9282`
- **XGBoost**: TN=3848, FP=7, FN=7, TP=138 | Temporal Mean PR-AUC=`0.96291`, Temporal Mean F1=`0.92665`
- **LightGBM**: TN=3847, FP=8, FN=7, TP=138 | Temporal Mean PR-AUC=`0.95979`, Temporal Mean F1=`0.91806`
- **HistGradientBoosting**: TN=3847, FP=8, FN=9, TP=136 | Temporal Mean PR-AUC=`0.95734`, Temporal Mean F1=`0.90782`
- **Isolation Forest**: TN=3845, FP=10, FN=37, TP=108 | Temporal Mean PR-AUC=`0.88725`, Temporal Mean F1=`0.81688`
- **Local Outlier Factor**: TN=3241, FP=614, FN=42, TP=103 | Temporal Mean PR-AUC=`0.666`, Temporal Mean F1=`0.6331`

## 3. Champion Calibrated Performance

- **Brier Score:** `0.00267` | **ECE:** `0.00241`
- **Calibrated PR-AUC:** `0.98149` | **Calibrated F1:** `0.95172` | **Decision Threshold:** `0.39963`

## 4. Visual Comparison Charts

![model_comparison_metrics.png](model_comparison_metrics.png)
![pr_curves_and_efficiency.png](pr_curves_and_efficiency.png)