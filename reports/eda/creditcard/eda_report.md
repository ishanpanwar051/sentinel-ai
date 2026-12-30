# EDA Report: credit_card_fraud_synthetic_demo

- **Provenance:** `SYNTHETIC DEMO FALLBACK` (`synthetic_demo_creditcard_generator`)
- **Generated At:** `2026-12-18T09:03:42.277254+00:00`
- **Schema Valid:** `True`
- **Notes:** SYNTHETIC DEMO DATASET (creditcard.csv unavailable): Simulates PCA V1-V28, Time, and Amount solely for pipeline validation and EDA. Never cite as public Kaggle metrics.

## 1. Dataset Overview & Integrity

- **Total Rows:** `12,012` | **Columns:** `31`
- **Exact Duplicate Rows:** `12` (`0.0999%`)
- **Primary Key Duplicates:** `0`
- **In-Memory Size:** `2.84 MB`
- **Genuine Count:** `11,959` | **Fraud Count:** `53`
- **Fraud Rate:** `0.4412%` | **Imbalance Ratio:** `225.64:1`

### Validation Warnings
- Detected 12 exact duplicate rows; cleaning will deduplicate.
- Severe class imbalance detected (fraud_rate=0.4412%).

## 2. Missing Value Analysis

No missing values detected.

## 3. Transaction Amount Distribution

- **Overall Mean / Median:** `$52.64` / `$27.09` (Skewness: `11.6`)
- **Percentiles (Q25 / Q75 / P95 / P99 / Max):** `$12.50` / `$57.93` / `$175.75` / `$400.23` / `$3,183.92`
- **IQR Outliers:** `1,104` (`9.19%`)
- **Fraud Mean / Median:** `$204.86` / `$18.83`
- **Genuine Mean / Median:** `$51.96` / `$27.09`

## 4. Suspicious Transaction Patterns

- Elevated fraud concentration at hour 23:00 (1.01% vs 0.44% overall baseline).
- Higher average transaction amount in fraud ($204.86 vs $51.96 genuine, 3.94x).
- Strongest linear target correlations: V17 (-0.195), V10 (-0.189), V12 (-0.188).

## 5. Top Target Correlations

| Feature | Correlation with Target |
| :--- | ---: |
| `V17` | `-0.19473` |
| `V10` | `-0.18889` |
| `V12` | `-0.18775` |
| `V14` | `-0.18706` |
| `V11` | `+0.17360` |
| `V4` | `+0.14106` |
| `Amount` | `+0.10783` |
| `V7` | `-0.09953` |
| `V3` | `-0.09294` |
| `V2` | `-0.07367` |
| `V13` | `+0.01440` |
| `V6` | `+0.01418` |

## 6. Generated Charts

- `01_class_imbalance.png`
![01_class_imbalance.png](01_class_imbalance.png)
- `02_amount_distribution.png`
![02_amount_distribution.png](02_amount_distribution.png)
- `03_fraud_patterns.png`
![03_fraud_patterns.png](03_fraud_patterns.png)
- `04_correlation_matrix.png`
![04_correlation_matrix.png](04_correlation_matrix.png)
