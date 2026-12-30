# SentinelAI — Intelligent Financial Fraud Detection, Behavioural Analysis & Explainable AI Platform

> **Live Web App (Frontend):** https://sentinel-ai-web.vercel.app  
> **Backend Blueprint:** One-click Docker API deploy via [`render.yaml`](render.yaml) (FastAPI + XGBoost `v20261225.115243` + SHAP + NetworkX + MLflow)  
> *Note: Backend runs locally or on Render/Docker; set `VITE_API_BASE_URL` on Vercel to connect the live web UI to your deployed API.*

SentinelAI is a full-stack, CPU-friendly fraud detection engineering platform built with **FastAPI**, **Scikit-learn / XGBoost / LightGBM / Imbalanced-learn**, **SHAP**, **MLflow**, **PostgreSQL / SQLAlchemy + Alembic**, **Redis**, **Streamlit + Plotly**, and **Docker Compose**.

> **Simulation & Scope Notice:** The pre-trained operational bundle is fitted on simulated transactions (`is_synthetic_demo=true`) for development and demonstration. SentinelAI never connects to live payment networks, and transaction blocking is strictly a database state simulation (`simulated_blocked`) gated by explicit human operator approval.

---

## 1. Project Overview

Financial fraud causes billions in annual chargeback losses while genuine cardholders abandon merchants when blunt rule engines trigger excessive false declines. SentinelAI addresses both sides of this trade-off with a multi-layered risk platform:

1. **Calibrated Supervised ML + Unsupervised Anomaly Ensemble** evaluated strictly on imbalance-aware metrics (`PR-AUC`, `Recall`, `F1`, `FPR`, `Brier Score`, `ECE`).
2. **Causal Customer Behavioural Profiling** tracking historical spending baselines, rolling velocity (`10m` / `1h` / `24h` / `7d` / `30d`), device/location/IP novelty, and circular hour deviations strictly prior to the evaluated transaction (`t_prior < t_current`), with explicit cold-start reporting (`INSUFFICIENT_HISTORY`).
3. **Model-Grounded SHAP Explainable AI** surfacing global drivers and per-transaction positive/negative factor attributions alongside human-readable risk rationales.
4. **Human-in-the-Loop Governance & MLOps** uniting PostgreSQL persistence (`8` tables), Redis caching & rate limiting, MLflow experiment tracking & model registry, PSI/KS drift monitoring, delayed chargeback recall/FPR tracking, and RBAC-protected REST APIs with a 9-page Dark/Light FinTech UI.

---

## 2. Problem Statement

Production fraud systems fail most commonly due to four engineering pitfalls:
- **Accuracy Illusion & Imbalance Neglect:** At `<3%` fraud prevalence, a naive classifier predicting all-genuine achieves `>97%` accuracy while missing 100% of fraud.
- **Temporal & Preprocessing Leakage:** Scaling on full datasets, random splitting across time-ordered customer histories, or running SMOTE before CV leaks future signal and yields inflated offline metrics that collapse in production.
- **Uncalibrated / Opaque Scores:** Class-weighted or oversampled tree scores and anomaly distances are not true probabilities, making risk thresholds and human triage brittle without calibration (`Platt` / `Isotonic`) and local feature explanations (`SHAP`).
- **Missing Operational Controls:** Lack of audit trails, RBAC, human confirmation gates for blocking/deployment, and train/serve feature parity turns strong ML prototypes into unsafe production software.

SentinelAI solves these directly via shared train/serve feature engineering, chronological splits, SMOTE-strictly-inside-CV, calibrated probabilities separated from `0–100` composite risk scores, SHAP attributions, and RBAC/human-approval workflows.

---

## 3. Key Features

- **6-Algorithm ML Benchmark & Calibration (`ml/`)**: Trains and tunes `Logistic Regression` (SMOTE inside CV folds), `Random Forest`, `XGBoost`, `LightGBM`, `Isolation Forest`, and `Local Outlier Factor (novelty=True)` with `RandomizedSearchCV` (`average_precision`), temporal expanding validation, Platt/isotonic calibration, and validation-first champion selection.
- **Public + Operational Dataset Pipelines (`ml/data/`, `ml/eda.py`)**: Validated schema adapters for Kaggle Credit Card Fraud (`creditcard.csv`), IEEE-CIS (`train_transaction.csv` + `train_identity.csv`), and the clearly labelled synthetic operational generator without fabricating unavailable dataset columns.
- **Causal Behavioural Profiling (`ml/features/behavioural.py`)**: Evaluates 6 structured risk indicators (unusual amount, unusual timing, new device, unusual location/IP mismatch, rapid repeat velocity, sudden 7d vs 30d spend shift) and reports explicit cold-start status when no prior customer history exists.
- **Composite Risk Scoring & Decision Engine (`ml/inference/`)**: Outputs calibrated `fraud_probability`, composite `0–100` `risk_score` (`Low Risk 0–29`, `Medium Risk 30–69`, `High Risk 70–100`), uncertainty-aware `prediction_confidence`, and simulation-only recommended actions.
- **SHAP Explainability (`ml/explainability/`)**: Real global mean `|SHAP|` rankings and per-transaction positive/negative SHAP values driving text rationales.
- **Hardened FastAPI Backend (`backend/`)**: 20 `/api/v1` endpoints, HS256 JWT authentication, bcrypt hashing (`<=72B` enforced), RBAC (`admin`, `analyst`, `viewer`), SQLAlchemy 2.0 async pooling across 8 tables + Alembic migrations, Redis sliding-window rate limiting & caching (with resilient in-memory fallback), and immutable audit logging.
- **9-Page Dark/Light Streamlit Dashboard (`dashboard/`)**: Real-time Executive Overview, Live Stream Monitoring, Single/Batch Fraud Analyzer, Forensic Transaction History, Human-Gated Fraud Alerts, Customer Behaviour Analysis, Model Performance & MLflow Governance, Explainable AI, and System Health & Drift Monitoring.
- **MLOps, Drift & Container Stack (`ml/mlops/`, `docker/`)**: MLflow experiment tracking & Model Registry (`SentinelAI_Fraud_Detector`), PSI/KS feature drift detection (with graceful SciPy fallback when `evidently` conflicts with Pandas `3.x`), 5-service `docker-compose.yml` (`postgres`, `redis`, `mlflow`, `backend`, `dashboard`), and GitHub Actions CI/CD.

---

## 4. System Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for ER diagrams, data flows, sequence diagrams, Redis caching strategy, and ADR summaries.

```text
Streamlit Dashboard (:8501) ──(JWT JSON)──▶ FastAPI Backend (:8000)
                                              ├── Auth, RBAC & Rate Limiter
                                              ├── Behavioural Service ◀──▶ PostgreSQL (8 Tables) + Redis Cache
                                              ├── ML + Anomaly + Risk Scorer + SHAP (CPU threadpool)
                                              └── MLflow Tracking & Model Registry (:5000)
```

---

## 5. Technology Stack

- **Backend API:** Python `3.12`, FastAPI `>=0.115`, Uvicorn, Pydantic v2, Pydantic-Settings, `httpx`, `python-json-logger`
- **Machine Learning & XAI:** Scikit-learn `>=1.5`, XGBoost `>=2.1`, LightGBM `>=4.5`, Imbalanced-learn `>=0.12`, SHAP `>=0.46`, Pandas, NumPy, SciPy, Joblib, Matplotlib, Seaborn
- **Database, Caching & Security:** PostgreSQL 16 (`asyncpg` + `psycopg2-binary`), SQLAlchemy `2.0` async, Alembic, SQLite (`aiosqlite` local fallback), Redis 7 (`redis.asyncio`), `PyJWT`, `bcrypt`
- **Dashboard & Visualization:** Streamlit `>=1.40`, Plotly `>=5.24`
- **MLOps, Deployment & QA:** MLflow, Docker (multi-stage builds) & Docker Compose, GitHub Actions, Pytest, `pytest-asyncio`, Ruff, `pip-audit`

---

## 6. Installation & Local Quick Start

Requires Python `3.11+` (`3.12` recommended, CPU-only, designed for an 8 GB RAM workstation):

```bash
git clone <repository-url>
cd "fraud detection system"

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Launch services locally (uses SQLite `sentinel_local.db` + in-memory Redis fallback automatically if Postgres/Redis daemons are not running):

```bash
# 1. Seed 120 simulated transactions through the live ML + Behavioural + SHAP engine
python -m scripts.seed_demo_data

# 2. Start FastAPI backend (:8000)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 3. Start Streamlit dashboard (:8501) in a second terminal
streamlit run dashboard/app.py --server.port 8501
```

Default local development accounts (defined in `.env.example`, disabled by setting `SEED_DEMO_USERS=false`):
- **Admin:** `admin@sentinelai.dev` / `SentinelAdmin!2026`
- **Analyst:** `analyst@sentinelai.dev` / `SentinelAnalyst!2026`
- **Viewer:** `viewer@sentinelai.dev` / `SentinelViewer!2026`

---

## 7. Dataset Information

SentinelAI enforces strict provenance isolation across three dataset tracks ([docs/datasets.md](docs/datasets.md)):
1. **Operational Synthetic Demo Generator (`operational_transactions_demo`):** Generates `20,000` cleaned time-ordered multi-customer transactions (`2.8%` overall fraud prevalence) exercising realistic fraud typologies (account takeover spikes, night/cross-border anomalies, headless-browser swaps, card-testing bursts, stealth probes) alongside `CUST-1000`..`CUST-*` baselines.
2. **Credit Card Fraud Detection Dataset (`creditcard.csv`):** Validated via `CreditCardDatasetAdapter` (`Time`, `V1..V28`, `Amount`, `Class`). Missing operational attributes (`customer_id`, `device_info`, `ip_address`) are explicitly marked unavailable. Synthetic schema-matching fallback EDA (`12,012` rows, `0.4412%` fraud) is generated in [reports/eda/creditcard/eda_report.md](reports/eda/creditcard/eda_report.md) when the CSV is absent.
3. **IEEE-CIS Fraud Detection Dataset (`train_transaction.csv` + optional `train_identity.csv`):** Validated via `IEEECISDatasetAdapter`. Preserves real high-missingness patterns (e.g., `74.455%` missing `R_emaildomain`, `64.963%` missing `DeviceType`/`DeviceInfo` in [reports/eda/ieee_cis/eda_report.md](reports/eda/ieee_cis/eda_report.md)) for train-only missing-indicator and imputation pipelines.

---

## 8. Model Training Instructions

Run the complete preprocessing, EDA, 6-model training/HPO/MLflow registration, evaluation, and SHAP reporting pipeline cleanly on CPU:

```bash
# 1. Exploratory Data Analysis & Preprocessing verification
python -m scripts.run_eda --dataset both
python -m scripts.run_preprocessing --dataset all --n-synthetic 6000

# 2. Train, CV/tune & compare all 6 algorithms + calibrate + register champion in MLflow
python -m ml.training.train_pipeline --dataset operational --n-synthetic 20000

# 3. Generate Phase 5 threshold/calibration evaluation & Phase 6 SHAP reports
python -m scripts.evaluate_models --n-synthetic 20000
python -m scripts.run_explainability
```

Or train against real public Kaggle CSVs placed in `ml/data/raw/`:
```bash
python -m ml.training.train_pipeline --dataset creditcard --path ml/data/raw/creditcard.csv
python -m ml.training.train_pipeline --dataset ieee_cis --path ml/data/raw/train_transaction.csv --identity-path ml/data/raw/train_identity.csv
```

---

## 9. API Documentation

Full endpoint schemas, RBAC rules, validation rules, error formats, and cURL/JSON examples are documented in **[API_DOCUMENTATION.md](API_DOCUMENTATION.md)**. Key endpoints under `/api/v1`:
- `POST /auth/login`, `POST /auth/register`, `GET /auth/me`
- `POST /transactions/analyze`, `POST /transactions/batch`, `GET /transactions`, `GET /transactions/{transaction_id}`
- `GET /fraud/alerts`, `POST /fraud/alerts/{alert_id}/decision`
- `GET /analytics/overview`, `GET /analytics/audit-logs`
- `GET /customers`, `GET /customers/{customer_id}/behavior`, `POST /customers/{customer_id}/behavior/evaluate`
- `GET /models/performance`, `GET /models/explainability/global`, `GET /models/drift`, `GET /models/monitoring`, `POST /models/monitoring/feedback`, `GET /models/mlflow/runs`, `GET /models/mlflow/registry`, `POST /models/{id}/submit-approval`, `POST /models/{id}/promote`, `POST /models/{id}/rollback`
- `GET /health`

Interactive OpenAPI Docs (verified live): `http://localhost:8000/docs` and `http://localhost:8000/redoc`.

---

## 10. Dashboard Screenshots (Real Live Captures)

Captured directly via Playwright against the running FastAPI (`:8000`) + Streamlit (`:8501`) application with persisted database records and live SHAP explanations:

| Page 1 — Executive Overview (Dark Theme) | Page 1 — Executive Overview (Light Theme) |
| :---: | :---: |
| ![Overview Dark](docs/screenshots/01_overview_dark.png) | ![Overview Light](docs/screenshots/10_overview_light.png) |

| Page 2 — Live Transaction Monitoring | Page 3 — Real-Time Scoring & Local SHAP |
| :---: | :---: |
| ![Live Monitoring](docs/screenshots/02_live_monitoring.png) | ![Fraud Detection SHAP](docs/screenshots/03_fraud_detection_shap.png) |

| Page 4 — Transaction History & Audit | Page 5 — Human-Gated Fraud Alerts |
| :---: | :---: |
| ![Transaction History](docs/screenshots/04_transaction_history.png) | ![Fraud Alerts](docs/screenshots/05_fraud_alerts.png) |

| Page 6 — Customer Behavioural Profiling | Page 7 — Model Performance & Governance |
| :---: | :---: |
| ![Customer Behaviour](docs/screenshots/06_customer_behaviour.png) | ![Model Performance](docs/screenshots/07_model_performance.png) |

| Page 8 — Global & Local Explainable AI (SHAP) | Page 9 — System Health & Live Drift Monitoring |
| :---: | :---: |
| ![Explainable AI](docs/screenshots/08_explainable_ai.png) | ![System Health](docs/screenshots/09_system_health.png) |

---

## 11. Evaluation Methodology

- **Chronological Splitting (`60% / 20% / 20%`):** Strictly time-ordered split (`12,000` train / `4,000` validation & calibration / `4,000` untouched test) plus 3-fold expanding temporal validation.
- **Imbalance-Aware Ranking:** Primary optimization and champion selection use **Validation PR-AUC** (`average_precision`) with operational False Positive Rate ceilings (`<= 4%` in training HPO, `<= 3%` in Phase 5 selection), never raw accuracy.
- **Zero Fold Leakage:** `Logistic Regression` applies SMOTE strictly inside `StratifiedKFold` CV folds via `imblearn.pipeline.Pipeline`; `Random Forest`, `XGBoost`, and `LightGBM` use class/sample weighting; `Local Outlier Factor` (`novelty=True`) and `Isolation Forest` fit strictly on training observations.
- **Probability Calibration:** Evaluated via Brier Score and Expected Calibration Error (ECE) on untouched held-out test data; detailed in [MODEL_CARD.md](MODEL_CARD.md).

---

## 12. Actual Model Performance

Measured verbatim on the untouched chronological test set (`N=4,000`, `145` fraud positives, `operational_transactions_demo`, version `v20261218.091119`, source [`models/model_comparison.json`](models/model_comparison.json)):

| Model | Family | Strategy | PR-AUC | ROC-AUC | F1 Score | Precision | Recall | FPR |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(Champion, Calibrated)* | Supervised | Class Weighting + Platt Sigmoid | **0.98373** | **0.99857** | 0.95105 | 0.96454 | 0.93793 | 0.00130 |
| XGBoost | Supervised | Class Weighting | 0.98170 | 0.99807 | 0.94915 | 0.93333 | **0.96552** | 0.00259 |
| LightGBM | Supervised | Class Weighting | 0.98042 | 0.99676 | **0.95439** | **0.97143** | 0.93793 | **0.00104** |
| Logistic Regression | Supervised | SMOTE (inside CV) | 0.97046 | 0.99841 | 0.90476 | 0.89262 | 0.91724 | 0.00415 |
| Isolation Forest | Unsupervised | Anomaly Detection | 0.92994 | 0.99492 | 0.83986 | 0.86765 | 0.81379 | 0.00467 |
| Local Outlier Factor | Unsupervised | Novelty Detection (`novelty=True`) | 0.44834 | 0.88005 | 0.34697 | 0.22747 | 0.73103 | 0.09339 |

- **Champion Calibrated Test Summary (`sigmoid_platt`, threshold `0.3775`):** Brier Score `0.00306` | ECE `0.00645` | Confusion Matrix `TN=3850, FP=5, FN=9, TP=136`.
- **Empirical CPU Runtime Benchmarks ([reports/quality_audit_metrics.json](reports/quality_audit_metrics.json)):** Single-tx ML+SHAP mean `298.73 ms` (`P95 341.72 ms`), FastAPI `POST /transactions/analyze` mean `390.74 ms` (`P95 445.02 ms`), `GET /transactions` mean `73.21 ms`, RSS memory after bundle load `250.74 MiB`.

---

## 13. Docker Deployment

Launch the complete 5-service stack (`postgres`, `redis`, `mlflow`, `backend`, `dashboard`):

```bash
cp .env.example .env
docker compose up --build
```

- Streamlit Dashboard: `http://localhost:8501`
- FastAPI Swagger UI: `http://localhost:8000/docs`
- MLflow Tracking UI: `http://localhost:5000`

Stop, inspect, or reset:
```bash
docker compose ps
docker compose logs -f backend
docker compose stop
docker compose down          # Preserves persistent PostgreSQL, Redis, MLflow & model volumes
docker compose down -v       # Full reset including volumes
```

See [docs/deployment.md](docs/deployment.md) for troubleshooting, resource tuning, and GitHub Actions CI details.

---

## 14. Current Limitations

1. **Docker Daemon Offline in Local Audit Environment:** `docker compose config --quiet` passed (`exit 0`) and multi-stage Dockerfiles + GitHub Actions CI validation (`.github/workflows/ci.yml`) are implemented, **however** live `docker compose up --build` could not be executed locally because Docker Desktop (`dockerDesktopLinuxEngine`) was stopped on this host.
2. **PostgreSQL & Redis Live Daemons Offline Locally:** End-to-end verification and test suites executed against SQLite (`sqlite+aiosqlite`) and `RedisService`'s in-memory fallback cleanly. Live `postgres:16-alpine` pooling and `redis:7-alpine` distributed caching/rate-limiting should be verified after starting Docker Desktop.
3. **Synthetic Demo Weights:** `models/sentinel_model_bundle.joblib` was trained on synthetic transactions (`operational_transactions_demo`) rather than real institutional fraud data.
4. **Evidently AI vs Pandas 3.x:** `evidently==0.7.23` fails import under `pandas==3.1.2`; SentinelAI automatically falls back to SciPy two-sample KS tests + PSI (`evidently.engine="scipy_psi_ks_fallback"`).
5. **CPU Synchronous SHAP Latency (`~299 ms`):** Computing `TreeExplainer` SHAP attributions inline on CPU yields `~3.34 tx/s` single-process throughput (`2.50 req/s` end-to-end concurrent HTTP scoring); ultra-low latency SLAs (`<50 ms` P95) should offload SHAP generation to alert/detail inspection or scale worker replicas behind a load balancer.

---

## 15. Future Improvements

- Execute full `docker compose up --build` and integration smoke tests against live `postgres:16-alpine`, `redis:7-alpine`, and `mlflow` HTTP server containers.
- Retrain and benchmark on full Kaggle IEEE-CIS & real-world labeled production streams with asynchronous background SHAP computation for `<50 ms` scoring SLAs.
- Add token revocation / refresh tokens and external OIDC/SSO integration for enterprise deployments.
- Add Prometheus `/metrics` endpoint alongside Grafana alerts for distributed multi-worker observability.
- Support asynchronous batch workers (e.g., ARQ/Celery) for multi-thousand-row batch scoring and automated scheduled drift checks (still requiring human approval before model promotion).

---

## Engineering & Compliance Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture, ER schema, causal data flow & ADR log
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md) — Complete REST endpoint contracts, RBAC & error formats
- [MODEL_CARD.md](MODEL_CARD.md) — Feature schema, calibration analysis, actual test metrics & limitations
- [SECURITY.md](SECURITY.md) — Security controls, CVE/AST audit evidence & production checklist
- [CONTRIBUTING.md](CONTRIBUTING.md) — Setup, ML/leakage invariants, linting & testing workflow
- [Quality Audit Report](docs/quality_audit_report.md) — Empirical Phase 14 security, test & benchmark audit
