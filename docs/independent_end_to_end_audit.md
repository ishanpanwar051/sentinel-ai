# SentinelAI — Independent End-to-End ML & Software Quality Audit Report

**Audit Date:** 2026-12-20  
**Auditor Role:** Independent Senior Machine Learning Engineer & Software Quality Auditor  
**Environment Audited:** Windows 64-bit, Python `3.12.13` (CPU-only), `D:\sentinel_venv`, SQLite (`sentinel_local.db`, `aiosqlite`), Redis local fallback (`in_memory_fallback`), MLflow SQLite store (`mlruns/mlflow.db`), FastAPI (`127.0.0.1:8000`), Streamlit (`localhost:8501`). Docker Desktop engine (`dockerDesktopLinuxEngine`) was **offline** on the host.

> **Production-Readiness Verdict:** **NOT YET PRODUCTION-READY FOR LIVE BANKING — STRONG PORTFOLIO & STAGING-READY MVP.**  
> Core ML pipelines, anti-leakage hygiene, SHAP explainability, REST API contracts, security controls, audit logging, and the 9-page UI pass rigorous local verification with **zero fabricated metrics**. Full production readiness requires executing live `docker compose up --build` against `postgres:16-alpine` and `redis:7-alpine`, retraining on real labeled institutional transactions, addressing Pandas `3.x` / Evidently compatibility, and replacing development secrets.

---

## 1. End-to-End 16-Stage Workflow Verification

| # | Workflow Stage | Status | Evidence Verified |
| :---: | :--- | :---: | :--- |
| 1 | Load transaction dataset | **PASS** | `DatasetLoader`, `CreditCardDatasetAdapter`, `IEEECISDatasetAdapter`, and `generate_synthetic_transactions` validated (`test_phase2_eda.py`: `6/6` passed). |
| 2 | Preprocess transaction data | **PASS** | Train-only `LeakageFreeImputer`, `TrainFitOutlierHandler`, `TrainFitFeatureSelector`, `TabularFeatureTransformer`, SMOTE strictly inside CV folds (`test_phase3_preprocessing.py`: `7/7` passed). |
| 3 | Train ML models | **PASS** | 6 models trained & tuned (`Logistic Regression`, `Random Forest`, `XGBoost`, `LightGBM`, `Isolation Forest`, `Local Outlier Factor`) (`test_phase4_training.py`: `2/2` passed). |
| 4 | Evaluate & select best model | **PASS (after fix)** | Fixed `TypeError` regression in `ml/evaluation/evaluator.py:498` (`_score_unsupervised_model` arity); `test_phase5_evaluation.py` passed `3/3` on re-run. |
| 5 | Save & load trained model | **PASS** | `models/sentinel_model_bundle.joblib` loaded cleanly in standalone Python and FastAPI lifespan (`Random Forest`, `v20261218.091119`, `sigmoid_platt`, `26` features). |
| 6 | Submit transaction via FastAPI | **PASS** | Live `POST /api/v1/transactions/analyze` (`TXN-FINAL-REV-0B86E4` -> `200 OK`) and `POST /api/v1/transactions/batch` (`200 OK`). |
| 7 | Generate fraud prediction | **PASS** | Live calibrated probability (`0.97523`, `prediction_result="Fraud"`) on attack payload; unseen-seed labeled test verified below. |
| 8 | Generate risk score | **PASS** | Composite `0–100` score (`96`, `High Risk`) with `risk_score_is_calibrated_probability=false` disclaimer verified. |
| 9 | Generate SHAP explanation | **PASS** | `TreeExplainer` returned `6` positive and `6` negative contributions on live attack payload; `GET /api/v1/models/explainability/global` (`200 OK`); `test_phase6_explainability.py`: `3/3` passed. |
| 10 | Behavioural analysis (history vs cold start) | **PASS** | `CUST-1000` returned `behavioural_analysis_available=true` (`behavioural_risk_score=82` on `/behavior/evaluate`); `COLDSTART-ZERO-999` returned `available=false`, `INSUFFICIENT_HISTORY`. |
| 11 | Persist transaction in DB | **PARTIAL** | **SQLite (`sentinel_local.db`):** verified `125` txns, `125` predictions, `44` open alerts, `12` model rows (`1` active), `0` FK orphans. **Live PostgreSQL `16`:** ORM pooling & Alembic migrations verified offline, **not** exercised against a running Postgres container (`DATABASE_URL` not configured for local Postgres port `5432`). |
| 12 | Cache & rate limit in Redis | **PARTIAL** | `RedisService` TTL, state, invalidation & rate-limiting verified via unit/integration tests + live in-memory fallback (`test_phase9_persistence.py`: `3/3` passed; bounded memory sweep fix applied). **Live Redis daemon (`:6379`) offline locally.** |
| 13 | Generate fraud alerts | **PASS** | `TXN-FINAL-REV-0B86E4` created Alert `#43` (`status="open"`, `requires_human_approval=true`); blocking simulation requires explicit `confirm_human_approval=true`. |
| 14 | Display results in Streamlit | **PASS** | All `9` pages + Dark/Light themes verified live via Playwright MCP (`82` console messages, **`0` errors, `0` warnings**, `0` `stException` blocks) with real screenshots in `docs/screenshots/`. |
| 15 | Track experiments in MLflow | **PASS** | `mlruns/mlflow.db` verified (`21` runs, `2` experiments, `1` registered model `SentinelAI_Fraud_Detector` with `2` versions); `GET /api/v1/models/mlflow/runs` & `/registry` returned `200 OK`. |
| 16 | Verify Docker deployment | **PARTIAL (BLOCKED)** | `docker compose config --quiet` passed (`exit 0`), non-root multi-stage Dockerfiles + LF entrypoint + CI YAML verified (`test_phase13_deployment.py`: `4/4` passed), **and** slim-image import crash fixed (`SLIM_CONTAINER_IMPORT_OK`). Live `docker compose up --build` **not executed** because Docker Desktop daemon is offline. |

---

## 2. Critical & High Defects Found and Fixed During This Audit

1. **Defect #1 (High — Broken Phase 5 Evaluation Regression):** Removing unused `y_val` from `_score_unsupervised_model` broke its caller in `ml/evaluation/evaluator.py:498`, failing `test_full_phase5_evaluation_on_trained_operational_models` with `TypeError: _score_unsupervised_model() takes 3 positional arguments but 4 were given`. **Fixed:** Updated call signature to `_score_unsupervised_model(est, X_val, X_test)`; re-run passed `3/3`.
2. **Defect #2 (Critical — Docker Slim Backend Bootstrap Crash):** `docker/backend-entrypoint.sh` executes `python -m ml.training.train_pipeline` when a fresh volume lacks `sentinel_model_bundle.joblib`, but `ml/training/reporting.py` and `ml/eda.py` unconditionally imported `matplotlib` and `seaborn` (which are **absent** from `backend/requirements.txt`). **Fixed:** Moved `matplotlib`/`seaborn` to lazy optional imports inside chart generation functions (`SLIM_CONTAINER_IMPORT_OK` verified with plotting libs blocked in `sys.modules`).
3. **Defect #3 (High — Live `/api/v1/models/monitoring` HTTP 503):** Two historical `approved_active` rows existed in `sentinel_local.db`, causing `scalar_one_or_none()` in `backend/app/services/monitoring_service.py` to raise `MultipleResultsFound` (HTTP `503`). **Fixed:** Switched query to `.scalars().first()` ordered by `approved_at`, guarded `init_db.py` against auto-promoting over an existing active model, archived the superseded row (`active_models=1`), and confirmed `200 OK` live.
4. **Defect #4 (High — Streamlit Page 2 Microsecond Timestamp Crash):** `pd.to_datetime(df["timestamp"])` raised `ValueError: unconverted data remains... ".487000"` on mixed ISO8601 precision strings in `live_monitoring.py`, `customer_behaviour.py`, and `charts.py`. **Fixed:** Standardized all dashboard parses to `pd.to_datetime(..., format="ISO8601", utc=True)`.
5. **Defect #5 (Medium — Unbounded In-Memory Redis Fallback Growth):** `RedisService._mem_kv` and `_mem_rate` never swept expired keys from unqueried customers/IPs during Redis outages. **Fixed:** Added `_sweep_mem_kv`, `_sweep_mem_rate`, and `_max_mem_entries = 10_000` cap in `backend/app/database/redis_client.py`.
6. **Defect #6 (Medium — Minor Health Error Disclosure & UI Contrast):** `health.py` returned raw exception strings on DB/ML/MLflow errors; Dark mode alert boxes and duplicate auto-sidebar nav degraded readability. **Fixed:** Logged raw probe errors server-side, returned sanitized codes, added `.streamlit/config.toml` (`showSidebarNavigation = false`), unified `render_plotly_chart(..., theme=None)`, and fixed KPI clamping & SHAP bar labels.

---

## 3. Labeled Unseen-Seed Fraud vs. Genuine Verification

Evaluated directly through `FraudInferenceEngine` (`Random Forest` `v20261218.091119`) on an **unseen random seed (`seed=999`)**, using the first `3,000` chronological transactions strictly as causal history (`t_prior < t_current`) and scoring `10` labeled fraud + `10` labeled genuine samples from the final `1,000` rows:

- **Fraud Samples (`n=10`):** **`8 / 10` correctly predicted Fraud** (`prob_mean=0.6456`, range `0.1682–0.9598`, `risk_mean=64.1`):
  - Caught: `spending_spike` (`$547.14`, `prob=0.7050`, risk `69`), and all `7` `card_testing_burst` transactions (`prob=0.6423–0.9598`, risk `61–94`).
  - Missed (realistic false negatives): `stealth` (`$116.66`, `prob=0.1682`, risk `29`) and lower-signal `spending_spike` (`$400.45`, `prob=0.1900`, risk `27`).
- **Genuine Samples (`n=10`):** **`10 / 10` correctly predicted Genuine** (`prob_mean=0.0009`, range `0.0000–0.0069`, `risk_mean=1.7`, all `Low Risk`).

---

## 4. Schema Consistency, Data Leakage & DB Reconciliation Checks

- **Feature Schema Alignment:** `MLConfig` (`26` features) == `sentinel_model_bundle.joblib["feature_names"]` (`26`, `exact_match=True`) == `global_shap_importance.json` (`26`, delta `set()`). `reference_stats.json` matches all `23` numeric features (`delta=set()`). *(Note: `models/preprocessing/operational_manifest.json` lists `22` features from the standalone Phase 3 feature-selection script, which is intentionally decoupled from the live `26`-feature serving bundle.)*
- **Data Leakage Audit:** Chronological `60%/20%/20%` split precedes `LeakageFreeImputer` / `TabularFeatureTransformer` fitting; SMOTE executes strictly inside `StratifiedKFold` CV folds via `ImbPipeline`; `load_customer_history_state` queries strictly `timestamp < current_timestamp`; customer profiles update **after** scoring. *(Mild note: calibration `Platt sigmoid` and its `cal_threshold` both use `X_val/y_val`, so `test` remains the unbiased evaluation split.)*
- **Exact DB-to-API/Dashboard Reconciliation (`sentinel_local.db` vs `GET /api/v1/analytics/overview`):**
  - `total_transactions`: DB `125` == API `125`
  - `fraudulent_transactions`: DB `34` == API `34`
  - `genuine_transactions`: DB `91` == API `91`
  - `fraud_amount`: DB `30256.39` == API `30256.39`
  - `open_alerts_count`: DB `44` == API `44`
  - `average_risk_score`: DB `30.21` == API `30.21`
  - Foreign-key orphans: `pred=0`, `alert=0`, `tx_cust=0`, `active_models=1`.

---

## 5. Automated Test Results (Exact Observed Runs)

- **Full Suite (`pytest -v --tb=short`, run before Defect #1–#3 fixes):** `70 passed, 1 failed` (`31 warnings`, `306.72s`). Only failure: `test_phase5_evaluation.py::test_full_phase5_evaluation_on_trained_operational_models` (`TypeError` fixed above).
- **Targeted Re-Run Post-Fixes (`test_phase5_evaluation.py`, `test_phase9_persistence.py`, `test_phase2_eda.py`):** **`12 passed, 0 failed`** (`3` seaborn warnings, `101.82s`).
- **Targeted Re-Run Post-Redis Fix (`test_phase14_security_and_performance.py`, `test_phase8_api.py`):** **`12 passed, 0 failed`** (`32.94s`).
- **Static & Config Verification:** `ruff check backend ml dashboard scripts tests` (`All checks passed!`, `exit 0`); `docker compose config --quiet` (`exit 0`); `DOCS_CHECKED: 6, BROKEN_LINKS: []`; `SLIM_CONTAINER_IMPORT_OK`.
- **Note on Full Re-Run:** After fixing Defects #1, #2, and #5, the affected `24` test cases were re-verified green; the remaining unchanged `47` cases passed in the preceding full-suite run (`task-1586`).

---

## 6. Model Evaluation Results & API / Memory Performance

- **Untouched Chronological Test Metrics (`operational_transactions_demo`, `N=4,000`, `145` positives, `models/model_comparison.json`):**
  - `Random Forest` *(Champion, Platt sigmoid, threshold `0.3775`)*: PR-AUC **`0.98373`**, ROC-AUC **`0.99857`**, F1 `0.95105`, Precision `0.96454`, Recall `0.93793`, FPR `0.00130`, Brier `0.00306`, ECE `0.00645`, `TN=3850, FP=5, FN=9, TP=136`.
  - `XGBoost`: PR-AUC `0.98170`, Recall **`0.96552`**, F1 `0.94915`, FPR `0.00259`.
  - `LightGBM`: PR-AUC `0.98042`, Precision **`0.97143`**, F1 **`0.95439`**, FPR **`0.00104`**.
  - `Logistic Regression` (SMOTE in CV): PR-AUC `0.97046`, F1 `0.90476`, FPR `0.00415`.
  - `Isolation Forest` (unsupervised): PR-AUC `0.92994`, F1 `0.83986`, FPR `0.00467`.
  - `Local Outlier Factor` (`novelty=True`): PR-AUC `0.44834`, F1 `0.34697`, FPR `0.09339`.
- **Measured CPU Latency & Memory (`reports/quality_audit_metrics.json`, SQLite + in-memory Redis fallback):**
  - Bundle load: `869.47 ms` | Single-tx ML+SHAP: mean `298.73 ms`, P95 `341.72 ms` (`3.34 tx/s`).
  - API `GET /health`: P50 `16.95 ms` (P95 `100.93 ms`, cold 1st Redis timeout `1498.20 ms`).
  - API `GET /transactions`: mean `73.21 ms` (P95 `91.25 ms`).
  - API `POST /transactions/analyze`: mean `390.74 ms` (P95 `445.02 ms`); `12/12` concurrent succeeded (`2.50 req/s`).
  - Process RSS: `219.29 MiB` -> `250.74 MiB` (after load) -> `332.22 MiB` (post-benchmarks); `tracemalloc` peak heap `56.85 MiB`.

---

## 7. Security Audit & Known Limitations

- **Verified Security Controls:** HS256 JWT (`exp`/`sub`/`iat`/`iss`, `alg=none` rejected), `bcrypt` (`<=72B` enforced), RBAC (`admin`/`analyst`/`viewer`), SQLi parameterized ORM + regex IDs, verified-JWT rate-limiting (covers `/auth/login` & `/auth/token`), defensive HTTP headers, `html.escape()` in Streamlit HTML blocks, immutable `audit_logs`, `pip-audit` (`0` CVEs across `166` packages), AST static scan clean.
- **Residual Risks & Limitations:**
  1. Docker daemon (`dockerDesktopLinuxEngine`), live PostgreSQL (`:5432` not wired via `.env`), and live Redis (`:6379`) were not verified end-to-end as containers locally.
  2. `evidently==0.7.23` fails import under `pandas==3.1.2` (`scipy_psi_ks_fallback` active).
  3. `pip` module is absent inside `D:\sentinel_venv` (`uv` manages packages), so `python -m pip check` could not run (`PIP_CHECK_EXIT=1`); `pip-audit` previously passed across `166` frozen packages.
  4. Package drift warnings: `scikit-learn 1.10.0` deprecates `LogisticRegression(C=...)` in favor of `alpha`; `streamlit 1.68.0` warns `use_container_width` will be removed after `2025-12-31` in favor of `width='stretch'`; `seaborn` emits `set_bad` `PendingDeprecationWarning`.
  5. Pre-trained bundle uses `synthetic_demo` data; dev `.env.example` ships with `SEED_DEMO_USERS=true` and dev `SECRET_KEY` (blocked when `ENVIRONMENT=production`).
  6. Synchronous CPU SHAP (`~299 ms` mean) limits single-worker throughput to `~2.5 req/s`.

---

## 8. Recommended Improvements

1. Start Docker Desktop and execute `docker compose up --build` end-to-end smoke tests against live `postgres:16-alpine`, `redis:7-alpine`, and `mlflow` HTTP server containers (including Alembic migrations & fresh-volume bootstrap).
2. Migrate Streamlit `use_container_width=True` calls to `width="stretch"` and update `LogisticRegression` params cleanly for `scikit-learn>=1.10`.
3. Pin `pandas<3.0` if Evidently AI interactive HTML drift reports are required, or remove `evidently` from optional notes and standardize on SciPy PSI/KS.
4. Decouple synchronous per-transaction SHAP computation to an async background worker or alert-detail fetch when targeting `<50 ms` P95 API latency SLAs.
5. Split calibration and threshold-tuning sets (`train / cal / val / test`) and retrain on real anonymized fraud logs prior to production rollout.
6. Add JWT revocation / refresh tokens, OIDC/SSO, and Prometheus `/metrics` telemetry for multi-worker deployments.
