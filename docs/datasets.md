# SentinelAI Dataset & EDA Documentation

## Supported Datasets

SentinelAI supports three clearly separated dataset schemas with strict provenance tracking (`public_dataset`, `simulated_demo`, `derived_behavioural`). Raw datasets placed under `ml/data/raw/` are always treated as **read-only** and are never overwritten.

### 1. Credit Card Fraud Detection Dataset (`creditcard`)
- **Expected Raw File:** `ml/data/raw/creditcard.csv` (ULB / Kaggle European cardholders dataset)
- **Required Columns:** `Time`, `V1`–`V28` (PCA-transformed anonymized features), `Amount`, `Class` (`0` genuine, `1` fraud)
- **Unavailable Operational Fields (Never Fabricated):** `customer_id`, `merchant_id`, `payment_method`, `device_info`, `location`, `ip_address`
- **Typical Characteristics:** Extreme class imbalance (~0.172% fraud in public ULB data), no missing values in public CSV, right-skewed `Amount`, exact duplicate rows present in raw CSV.
- **Fallback When Unavailable:** `CreditCardDatasetAdapter.load_or_demo()` generates a clearly labelled `credit_card_fraud_synthetic_demo` (`is_synthetic=True`) dataset for development & EDA validation only.

### 2. IEEE-CIS Fraud Detection Dataset (`ieee_cis`)
- **Expected Raw Files:** `ml/data/raw/train_transaction.csv` and optional `ml/data/raw/train_identity.csv` (joined on `TransactionID`)
- **Required Columns:** `TransactionID`, `isFraud`, `TransactionDT`, `TransactionAmt`, `ProductCD`
- **Optional Rich Columns:** `card1`–`card6`, `addr1`, `addr2`, `P_emaildomain`, `R_emaildomain`, `DeviceType`, `DeviceInfo`, `V1`–`V339`
- **Unavailable Operational Fields:** `ip_address`, `merchant_id` (and `device_info` if `train_identity.csv` is omitted)
- **8 GB RAM Optimization:** `IEEECISDatasetAdapter.load()` supports `nrows` subsampling and `downcast=True` (`float64 -> float32`, integer downcast) to avoid memory exhaustion on CPU-only laptops without altering raw CSVs on disk.
- **Fallback When Unavailable:** `IEEECISDatasetAdapter.load_or_demo()` generates a clearly labelled `ieee_cis_synthetic_demo` (`is_synthetic=True`) dataset incorporating realistic missingness across email/device/V-columns and fraud distribution patterns.

### 3. Operational Demo Transaction Dataset (`operational`)
- Full 10-field transaction schema (`transaction_id`, `customer_id`, `amount`, `timestamp`, `merchant_id`, `payment_method`, `device_info`, `location`, `ip_address`, `is_fraud`) generated via `generate_synthetic_transactions()` (`is_synthetic=True`, `dataset_source="synthetic_demo"`).

---

## Validation & EDA Pipeline Usage

### Reusable CLI Script

```bash
# Run validation + full EDA + charts + Markdown/JSON reports for both Credit Card & IEEE-CIS
python -m scripts.run_eda --dataset all

# Fail strictly if raw CSV files are not present in ml/data/raw/
python -m scripts.run_eda --dataset creditcard --strict-raw
```

Generated reports and charts are saved under:
- `reports/eda/creditcard/` (`eda_report.md`, `eda_summary.json`, `01_class_imbalance.png`, `02_amount_distribution.png`, `03_fraud_patterns.png`, `04_correlation_matrix.png`)
- `reports/eda/ieee_cis/` (`eda_report.md`, `eda_summary.json`, `01_class_imbalance.png`, `02_amount_distribution.png`, `03_fraud_patterns.png`, `04_correlation_matrix.png`, `05_missing_values.png`)

### Notebook Exploration
- [02_creditcard_and_ieee_cis_eda.ipynb](../notebooks/02_creditcard_and_ieee_cis_eda.ipynb) invokes `DatasetLoader` and `run_eda_and_save_reports()` interactively.
