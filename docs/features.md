# SentinelAI Feature Engineering & Preprocessing Documentation

## Pipeline Overview

The SentinelAI preprocessing architecture ensures strict train-test isolation, zero temporal leakage, and identical feature definitions between offline batch training and online real-time FastAPI inference.

### Execution Order (Leakage-Free)

1. **Structural Cleaning & Deduplication (`ml/preprocessing/cleaner.py`)**
   - Removes exact duplicate rows and duplicate primary IDs (`transaction_id` / `TransactionID`).
   - Parses UTC timestamps, filters invalid negative amounts, and sorts chronologically.
2. **Row-Level & Causal Feature Engineering (`ml/features/engineering.py`, `ml/features/behavioural.py`)**
   - **Transaction Features:** `email_domain_match`, `has_device_info`, `pca_l2_norm` (Credit Card PCA L2 magnitude), `payment_method`, `merchant_category`, `device_type`.
   - **Time-Based Features:** `hour_of_day`, `day_of_week`, `is_weekend`, `is_night_tx`, cyclical `hour_sin` & `hour_cos`, `time_since_last_tx_hours`, `is_unusual_hour` (circular distance >= 5h from typical customer routine).
   - **Amount-Based Features:** `tx_amount_log` (`log1p`), `tx_amount_cents`, `is_round_amount`, `is_micro_amount`, causal `amount_vs_customer_avg_ratio`, `amount_zscore_customer`, `amount_exceeds_customer_max`.
   - **Frequency & Behavioural Velocity Features (Causal Past-Only):** `has_customer_history`, `prior_tx_count`, `tx_count_last_1h`, `tx_count_last_24h`, `failed_attempts_last_24h`, `spending_velocity_ratio_7d_vs_30d`, `is_new_device`, `is_new_location`, `is_new_ip_prefix`, `is_international_ip_mismatch`.
3. **Chronological Split (`60%` Train / `20%` Validation / `20%` Test)**
   - Prevents future transaction patterns from leaking into training parameters.
4. **Train-Only Cross-Row Fit Stages (`ml/preprocessing/pipeline_runner.py`)**
   - **Frequency & Group Amount Encoding (`TrainFitGroupAndFrequencyEncoder`):** Fits category proportions (`*_freq`), global Z-score mean/std, and group mean spend ratios (`*_vs_*_ratio`) strictly on `train_df`.
   - **Outlier Detection (`TrainFitOutlierHandler`):** Fits IQR (`3.0 * IQR`) and `99.9th` percentile clipping fences strictly on `train_df`, preserving fraud tail signals via explicit `*_is_outlier` and `outlier_feature_count` indicators.
   - **Missing Value Imputation (`LeakageFreeImputer`):** Fits numeric medians and categorical modes strictly on `train_df`.
   - **Scaling & Categorical Encoding (`TabularFeatureTransformer`):** Fits `RobustScaler` on numeric features and `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` on categoricals strictly on `train_df`.
   - **Feature Selection (`TrainFitFeatureSelector`):** Drops near-zero variance columns, prunes collinear pairs (`|r| >= 0.98`, retaining the higher mutual-information feature), and ranks features via `mutual_info_classif` strictly on `(X_train, y_train)`.
5. **Imbalance Handling & SMOTE-in-CV (`ml/preprocessing/imbalance.py`)**
   - SMOTE is wrapped inside `imblearn.pipeline.Pipeline` via `build_smote_training_pipeline()` so oversampling executes **only inside training CV folds**—validation and held-out test splits preserve their genuine imbalanced class distribution.
6. **Reproducible Serialization**
   - Fitted pipelines are persisted via `FraudPreprocessingPipeline.save()` (`models/preprocessing/<dataset>_preprocessor.joblib`) alongside JSON provenance manifests (`models/preprocessing/<dataset>_manifest.json`).
