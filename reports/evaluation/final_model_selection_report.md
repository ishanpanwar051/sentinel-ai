# SentinelAI Phase 5 — Final Model Evaluation & Selection Report

- **Generated At:** `2026-12-18T09:17:07.517480+00:00`
- **Dataset:** `operational_transactions_demo` (`SYNTHETIC DEMO`)
- **Validation-Selected Champion:** **Random Forest**
- **Selected Calibration Method:** `isotonic` (evaluated via 3-fold OOF validation Brier/ECE)
- **Optimal Operational Threshold:** `0.50000` (selected on validation under `FPR <= 0.03`)

## 1. Model Selection Comparison (Validation Selection -> Untouched Test Verification)

| Model | Family | Val PR-AUC | Val Op-Score | Test PR-AUC | Test Precision | Test Recall | Test F1 | Test FPR | Generalization |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Random Forest | supervised | 0.97231 | 0.94926 | 0.98373 | 0.96454 | 0.93793 | 0.95105 | 0.00130 | GOOD_GENERALIZATION |
| XGBoost | supervised | 0.96926 | 0.94339 | 0.98170 | 0.93333 | 0.96552 | 0.94915 | 0.00259 | GOOD_GENERALIZATION |
| LightGBM | supervised | 0.97197 | 0.94740 | 0.98042 | 0.97143 | 0.93793 | 0.95439 | 0.00104 | GOOD_GENERALIZATION |
| Logistic Regression | supervised | 0.90467 | 0.89844 | 0.97046 | 0.89262 | 0.91724 | 0.90476 | 0.00415 | GOOD_GENERALIZATION |
| Isolation Forest | unsupervised | 0.88905 | 0.86738 | 0.92994 | 0.86765 | 0.81379 | 0.83986 | 0.00467 | GOOD_GENERALIZATION |
| Local Outlier Factor | unsupervised | 0.54227 | 0.58939 | 0.44834 | 0.22747 | 0.73103 | 0.34697 | 0.09339 | OVERFITTING_RISK |

## 2. Calibration Analysis (Untouched Test Set)

- **Uncalibrated Test:** Brier=`0.00345`, ECE=`0.00912`
- **Calibrated (isotonic) Test:** Brier=`0.00249`, ECE=`0.00215`
- **Calibrated Champion Test Performance:** PR-AUC=`0.97758`, Precision=`0.96454`, Recall=`0.93793`, F1=`0.95105`, FPR=`0.0013`

## 3. False Positive & False Negative Diagnostics (Untouched Test Set)

- **False Positives:** `{'count': 5, 'mean_predicted_prob': 0.5326, 'min_predicted_prob': 0.5, 'max_predicted_prob': 0.663, 'mean_amount': 396.37, 'median_amount': 216.78, 'max_amount': 1446.22, 'by_payment_method': {'credit_card': 3, 'debit_card': 1, 'digital_wallet': 1}, 'by_fraud_pattern': {'none': 5}, 'is_new_device_rate': 0.0, 'is_new_location_rate': 0.8, 'is_international_ip_mismatch_rate': 0.8, 'has_customer_history_rate': 1.0}`
- **False Negatives:** `{'count': 9, 'mean_predicted_prob': 0.1327, 'min_predicted_prob': 0.0, 'max_predicted_prob': 0.2353, 'mean_amount': 107.22, 'median_amount': 76.64, 'max_amount': 254.15, 'by_payment_method': {'credit_card': 5, 'debit_card': 4}, 'by_fraud_pattern': {'stealth': 5, 'card_testing_burst': 4}, 'is_new_device_rate': 0.2222, 'is_new_location_rate': 0.3333, 'is_international_ip_mismatch_rate': 0.3333, 'has_customer_history_rate': 1.0}`

## 4. Threshold Comparison (Default 0.50 vs Optimized)

- **Default 0.50:** Precision=`0.96454`, Recall=`0.93793`, F1=`0.95105`, FPR=`0.0013`
- **Optimized (0.500):** Precision=`0.96454`, Recall=`0.93793`, F1=`0.95105`, FPR=`0.0013`

## 5. Visualizations

![01_precision_recall_comparison.png](01_precision_recall_comparison.png)
![02_confusion_matrices_grid.png](02_confusion_matrices_grid.png)
![03_threshold_optimization.png](03_threshold_optimization.png)
![04_calibration_reliability.png](04_calibration_reliability.png)
![05_generalization_gap.png](05_generalization_gap.png)
![06_error_analysis_fp_fn.png](06_error_analysis_fp_fn.png)