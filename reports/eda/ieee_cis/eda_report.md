# EDA Report: ieee_cis_synthetic_demo

- **Provenance:** `SYNTHETIC DEMO FALLBACK` (`synthetic_demo_ieee_cis_generator`)
- **Generated At:** `2026-12-18T09:03:44.602508+00:00`
- **Schema Valid:** `True`
- **Notes:** SYNTHETIC DEMO DATASET (train_transaction.csv unavailable): Simulates IEEE-CIS schema with missingness and realistic ProductCD/DeviceType patterns for development EDA only.

## 1. Dataset Overview & Integrity

- **Total Rows:** `12,010` | **Columns:** `27`
- **Exact Duplicate Rows:** `10` (`0.0833%`)
- **Primary Key Duplicates:** `10`
- **In-Memory Size:** `2.12 MB`
- **Genuine Count:** `11,590` | **Fraud Count:** `420`
- **Fraud Rate:** `3.4971%` | **Imbalance Ratio:** `27.6:1`

### Validation Warnings
- Detected 10 exact duplicate rows; cleaning will deduplicate.
- Detected 10 duplicate IDs in 'TransactionID'.

## 2. Missing Value Analysis

| Column | Missing Count | Missing % | Fraud Missing % | Genuine Missing % |
| :--- | ---: | ---: | ---: | ---: |
| `R_emaildomain` | 8,942 | 74.455% | 75.476 | 74.418 |
| `DeviceType` | 7,802 | 64.963% | 40.952 | 65.833 |
| `DeviceInfo` | 7,802 | 64.963% | 40.952 | 65.833 |
| `P_emaildomain` | 1,714 | 14.271% | 10.238 | 14.418 |
| `addr1` | 1,227 | 10.216% | 8.095 | 10.293 |
| `addr2` | 1,178 | 9.808% | 9.524 | 9.819 |
| `V11` | 1,029 | 8.568% | 5.476 | 8.68 |
| `V6` | 1,001 | 8.335% | 6.429 | 8.404 |
| `V12` | 993 | 8.268% | 7.381 | 8.3 |
| `V2` | 985 | 8.201% | 8.81 | 8.179 |
| `V3` | 969 | 8.068% | 7.619 | 8.085 |
| `V10` | 961 | 8.002% | 8.571 | 7.981 |
| `V7` | 947 | 7.885% | 6.905 | 7.921 |
| `V1` | 944 | 7.860% | 9.286 | 7.808 |
| `V8` | 944 | 7.860% | 6.905 | 7.895 |
| `V9` | 939 | 7.818% | 7.381 | 7.834 |
| `V5` | 933 | 7.769% | 8.095 | 7.757 |
| `V4` | 921 | 7.669% | 6.667 | 7.705 |
| `card2` | 359 | 2.989% | 2.857 | 2.994 |

## 3. Transaction Amount Distribution

- **Overall Mean / Median:** `$82.40` / `$54.68` (Skewness: `11.698`)
- **Percentiles (Q25 / Q75 / P95 / P99 / Max):** `$31.35` / `$98.29` / `$234.04` / `$442.62` / `$3,851.24`
- **IQR Outliers:** `846` (`7.04%`)
- **Fraud Mean / Median:** `$217.42` / `$128.16`
- **Genuine Mean / Median:** `$77.51` / `$53.53`

## 4. Suspicious Transaction Patterns

- Elevated fraud concentration at hour 11:00 (4.67% vs 3.50% overall baseline).
- Higher average transaction amount in fraud ($217.42 vs $77.51 genuine, 2.81x).
- Elevated fraud rate in ProductCD='C' (12.82%, 200/1560 txns).
- Elevated fraud rate in DeviceType='mobile' (6.27%, 123/1962 txns).
- Elevated fraud rate in card6='credit' (8.29%, 279/3366 txns).
- Elevated fraud rate in P_emaildomain='protonmail.com' (100.00%, 101/101 txns).
- Strongest linear target correlations: V7 (+0.304), V3 (+0.290), V1 (+0.280).

## 5. Top Target Correlations

| Feature | Correlation with Target |
| :--- | ---: |
| `V7` | `+0.30404` |
| `V3` | `+0.29001` |
| `V1` | `+0.27974` |
| `TransactionAmt` | `+0.23573` |
| `V4` | `-0.01505` |
| `addr1` | `+0.01143` |
| `V12` | `-0.00878` |
| `card2` | `-0.00781` |
| `V6` | `+0.00681` |
| `card1` | `-0.00676` |
| `V10` | `+0.00453` |
| `TransactionDT` | `-0.00394` |

## 6. Generated Charts

- `01_class_imbalance.png`
![01_class_imbalance.png](01_class_imbalance.png)
- `02_amount_distribution.png`
![02_amount_distribution.png](02_amount_distribution.png)
- `03_fraud_patterns.png`
![03_fraud_patterns.png](03_fraud_patterns.png)
- `04_correlation_matrix.png`
![04_correlation_matrix.png](04_correlation_matrix.png)
- `05_missing_values.png`
![05_missing_values.png](05_missing_values.png)
