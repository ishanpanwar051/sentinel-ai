# SentinelAI Model Lifecycle, MLflow Governance & Monitoring Guide

## 1. End-to-End Model Lifecycle

SentinelAI enforces a strict, human-gated MLOps lifecycle across experimentation, validation, registry staging, deployment approval, continuous monitoring, and rollback:

```text
[1. Data Cleaning & Causal Features]
                 │
                 ▼
[2. Chronological Train / Val / Test Split + SMOTE in CV Only]
                 │
                 ▼
[3. 6-Model Benchmark + Validation PR-AUC Selection + Platt Calibration]
                 │
                 ▼
[4. MLflow Run Logging + Model Artifact Versioning + Registry Registration]
                 │   (Status: `evaluated` / `pending_approval` — NEVER auto-deployed)
                 ▼
[5. Automated Validation Gates + Explicit Admin Sign-Off]
                 │   (`PR-AUC >= 0.40`, `ROC-AUC >= 0.55`, Supervised `Recall >= 0.40`, `confirm_validation_passed=true`)
                 ▼
[6. Active Serving (`approved_active`, MLflow alias `champion`)]
                 │
                 ▼
[7. Continuous Production Monitoring]
   - Prediction Distribution (tiers, probabilities, quantiles)
   - Feature & Data Drift (PSI, KS-Test, optional Evidently AI)
   - API Errors (4xx/5xx counts & rates) & Prediction Latency (API + ML/SHAP P50/P95/P99)
   - Delayed Ground-Truth Fraud Recall & False Positive Rate
                 │
                 ▼  (If drift, FPR spike, or recall drop requires intervention)
[8. Human-Approved Rollback (`POST /api/v1/models/{id}/rollback`)]
   - Explicit `confirm_rollback=true` + audit reason required
   - Restores prior validated version to `approved_active` / MLflow `champion`
   - Marks faulty active version `rolled_back` & swaps archived bundle if present
```

---

## 2. MLflow Tracking & Model Registry Architecture

- **Tracking URI & Experiment:** Configured via `MLFLOW_TRACKING_URI` (default SQLite store under `mlruns/mlflow.db`) and `MLFLOW_EXPERIMENT_NAME` (`SentinelAI-Fraud-Detection`).
- **Parameters Logged:** Model family (`supervised` / `unsupervised`), dataset provenance (`dataset_name`, `is_synthetic`), imbalance handling strategy (`SMOTE`, `class_weight`, `scale_pos_weight`), best tuned hyperparameters, calibration method (`sigmoid_platt`), selection criterion (`validation_pr_auc`), and training duration.
- **Metrics Logged:** Cross-validation `cv_pr_auc`, held-out `test_precision`, `test_recall`, `test_f1`, `test_roc_auc`, `test_pr_auc`, `test_fpr`, `test_brier`, `test_ece`, and calibrated champion metrics (`calibrated_test_*`).
- **Artifacts Stored:**
  - `model_comparison.json` & `model_comparison_report.md`
  - `global_shap_importance.json`
  - `reference_stats.json` (quantile histograms & means for drift detection)
  - `eda_summary.json`
  - MLflow serialized model (`calibrated_fraud_model`) registered as `SentinelAI_Fraud_Detector`
  - Complete versioned inference bundle (`models/versions/<version>/sentinel_model_bundle.joblib`, also logged under `inference_bundle` artifact path)
- **Registry Governance Aliases & Tags (MLflow 3.x):**
  - Aliases: `champion` (currently promoted serving version), `previous_stable` (prior approved baseline ready for rollback), `rolled_back` (demoted version).
  - Tags: `approval_status`, `reviewed_by`, `reviewed_at`, `review_notes`, `action`, `versioned_bundle_path`.

---

## 3. Production Monitoring Architecture

Implemented across [`ml/mlops/monitoring.py`](../ml/mlops/monitoring.py), [`ml/evaluation/drift.py`](../ml/evaluation/drift.py), and [`backend/app/services/monitoring_service.py`](../backend/app/services/monitoring_service.py), exposed via `GET /api/v1/models/monitoring` and rendered in Page 9 (**System Health & Production Model Monitoring**):

1. **Prediction Distribution:** Live counts across `Low Risk` (`0–29`), `Medium Risk` (`30–69`), and `High Risk` (`70–100`), predicted fraud rate, quantiles (`mean`, `std`, `p10`, `p50`, `p90`, `p99`), and a 10-bin probability histogram.
2. **Data & Feature Drift:** Evaluates Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS) tests per engineered feature against `models/reference_stats.json` once at least `15` live transactions exist:
   - `PSI < 0.10`: `OK`
   - `0.10 <= PSI < 0.25`: `WARNING`
   - `PSI >= 0.25`: `DRIFT_DETECTED`
   - **Evidently AI Note:** `ModelMonitoringEngine.evaluate_drift` probes `evidently` (`Report([DataDriftPreset()])`) when running in a compatible environment (`pandas<3.0`). Under `pandas>=3.0` (e.g., `pandas 3.1.2` in the current venv, where `evidently 0.7.x` raises `ImportError` on `pandas.core.dtypes.common.infer_dtype_from_object`), SentinelAI transparently reports `evidently.engine="scipy_psi_ks_fallback"` and evaluates exact PSI & KS statistics without runtime failures.
3. **Prediction Latency:** Tracks rolling end-to-end HTTP request latencies via middleware (`X-Process-Time-Ms`) alongside dedicated ML + behavioural + SHAP inference latencies (`avg`, `p50`, `p95`, `p99`, `max` ms). Emits a warning alert if inference P95 exceeds `250 ms`.
4. **API Errors:** Tracks total HTTP requests, `4xx` validation/auth counts, `5xx` server errors, status code distribution, and recent failed request records. Flags alerts if the `5xx` error rate exceeds `1.0%`.
5. **Delayed Ground-Truth Recall & False Positive Rate:** Fraud chargebacks and confirmations arrive asynchronously after scoring. Operators record verified outcomes (`actual_is_fraud`) via `POST /api/v1/models/monitoring/feedback` or `POST /api/v1/models/monitoring/feedback/batch`.
   - When `0` labels exist, monitoring explicitly reports `status="AWAITING_LABELS"` and `None` metrics (never fabricating live recall or FPR).
   - Once labels exist, live Precision, **Fraud Detection Recall**, **False Positive Rate**, F1, Brier score, and confusion matrix are computed directly from persisted predictions vs `actual_is_fraud`. Degradation alerts fire automatically if recall drops below `70%` (or drops `>= 15%` below held-out baseline) or FPR exceeds `5%`.
6. **Analyst Alert Disposition Outcomes:** Tracks `open`, `simulated_blocked`, `approved_genuine`, `dismissed`, and `escalated` human review outcomes.

---

## 4. Approval Workflow & Safe Rollback Strategy

### Mandatory Rules
1. **No Auto-Deployment:** Retrained or candidate models remain in `evaluated` / `pending_approval` state and are never activated automatically.
2. **Minimum Validation Gate:** Promotion and rollback verify test `PR-AUC >= 0.40`, `ROC-AUC >= 0.55`, and (for supervised models) `Recall >= 0.40`.
3. **RBAC + Explicit Confirmation + Audit Logging:**
   - **Submit Candidate (`POST /api/v1/models/{model_id}/submit-approval`):** Analyst or Admin moves an `evaluated` or `rolled_back` model into `pending_approval`.
   - **Approve & Promote (`POST /api/v1/models/{model_id}/promote`):** Admin only, requires `confirm_validation_passed=true`. Archives previous active model (`archived`), activates candidate (`approved_active`), updates MLflow alias `champion` / `previous_stable`, swaps versioned bundle if archived on disk, invalidates `models:performance` Redis cache, and logs `MODEL_PROMOTION_APPROVED` to `audit_logs`.
   - **Execute Rollback (`POST /api/v1/models/{model_id}/rollback`):** Admin only, requires `confirm_rollback=true` and non-empty `reason` (`>= 5` chars). Validates the target historical model passed offline gates, marks current active model `rolled_back`, restores target to `approved_active`, updates MLflow aliases (`champion` / `rolled_back`), restores backed-up/versioned bundle if present and reloads the live `FraudInferenceEngine`, invalidates cache, and logs `MODEL_ROLLBACK_EXECUTED` to `audit_logs`.
