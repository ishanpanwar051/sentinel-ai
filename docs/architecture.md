# SentinelAI – Phase 1 System & ML Architecture Specification

**Role:** Senior Software Architect & Machine Learning Architect  
**Target Hardware Envelope:** 8 GB RAM Laptop / CPU-only (No GPU required)  
**Simulation & Safety Policy:** Uses simulated/public datasets only; never connects to real banking systems; transaction blocking is simulation-only requiring explicit human approval.

---

## 1. Functional & Non-Functional Requirements Analysis

### 1.1 Functional Requirements
- **Real-Time & Batch Fraud Scoring:** Predict calibrated fraud probability (`0.0–1.0`), composite risk score (`0–100`), risk tier (`Low Risk 0–29`, `Medium Risk 30–69`, `High Risk 70–100`), and uncertainty-aware prediction confidence.
- **Multi-Paradigm ML Engine:** Train, cross-validate, tune, and compare 4 supervised algorithms (Logistic Regression, Random Forest, XGBoost, LightGBM) and 2 unsupervised anomaly detectors (Isolation Forest, Local Outlier Factor).
- **Dataset Integration & Provenance:** Validate, clean, profile (EDA), and train on Kaggle Credit Card Fraud (`creditcard.csv`), IEEE-CIS (`train_transaction.csv` + `train_identity.csv`), or clearly labelled `synthetic_demo` transactions without fabricating unavailable fields.
- **Causal Behavioural Profiling:** Track per-customer historical average/max/std amount, transaction velocity (1h/24h), typical circular active hour, common devices, locations, IP prefixes, recent failed attempts, and 7d vs 30d spending velocity; explicitly mark behavioural analysis unavailable on cold-start customers.
- **Explainable AI (SHAP):** Provide global feature importance and per-transaction local positive/negative SHAP attributions driving strictly model-grounded explanations.
- **Persistence, Caching & MLOps:** 8 PostgreSQL tables, Redis caching/state/rate-limiting, MLflow experiment tracking/registry, PSI + KS data drift monitoring, human-gated model promotion, and human-gated simulated transaction blocking.
- **Interactive FinTech UI:** 9-page Streamlit + Plotly monitoring dashboard with Dark/Light themes and RBAC-scoped controls.

### 1.2 Non-Functional Requirements & 8 GB RAM CPU-Only Budget

| Resource / Quality Attribute | Target / Constraint | Architectural Design Mechanism |
| :--- | :--- | :--- |
| **Total Host Memory Envelope** | `<= 2.6 GB` active stack (leaves ~5.4 GB for OS/browser on 8 GB laptop) | Compact Alpine Postgres (`256 MB` limit) + Redis (`128 MB`) + FastAPI (`768 MB`) + Streamlit (`512 MB`); offline training runs under `2.5 GB` peak |
| **GPU Dependency** | `0` GPUs required | XGBoost `tree_method="hist"`, LightGBM CPU, scikit-learn `n_jobs<=4` |
| **Single-Transaction Scoring + SHAP** | `< 200 ms` p95 | In-memory preloaded `joblib` bundle + fast `TreeExplainer` on single 26-feature row |
| **Data Leakage Prevention** | Zero temporal or fold leakage | Chronological split before fitting imputers/scalers; SMOTE inside CV folds only; strictly past-only causal customer state |
| **Security & Integrity** | Zero privilege escalation / SQLi | HS256 JWT + bcrypt (12 rounds) + RBAC (`admin`, `analyst`, `viewer`) + parameterized SQLAlchemy ORM + immutable `audit_logs` |

---

## 2. System Architecture & Component Responsibilities

### 2.1 Architecture Diagram

```mermaid
flowchart TB
    User["Operator / Analyst / Simulator"] --> UI["Streamlit Dashboard (Port 8501)"]
    Client["External REST Client"] --> API["FastAPI Gateway (Port 8000)"]
    UI --> API

    subgraph Backend["FastAPI Backend Layer (backend/app)"]
        Auth["Auth & RBAC (JWT + bcrypt)"]
        RL["Sliding-Window Rate Limiter"]
        BehSvc["Behavioural Profiling Service"]
        PredSvc["Prediction & Alert Orchestrator"]
        AuditSvc["Audit Logging Service"]
        API --> Auth --> RL --> PredSvc
        PredSvc --> BehSvc
        PredSvc --> AuditSvc
    end

    subgraph MLEngine["ML & XAI Engine (ml/)"]
        Feat["Causal Feature Extractor & Transformer"]
        Sup["Calibrated Supervised Model (PR-AUC Champion)"]
        Unsup["Isolation Forest Anomaly Detector"]
        Risk["Composite Risk Scorer (0-100)"]
        SHAP["SHAP Explainer (Global & Local)"]
        PredSvc --> Feat --> Sup --> Risk
        Feat --> Unsup --> Risk
        Feat --> SHAP
    end

    subgraph DataInfra["Storage & MLOps Infrastructure"]
        PG["PostgreSQL 16 (8 Tables + Pool)"]
        RD["Redis 7 (Cache + Velocity State + Rate Limit)"]
        MLF["MLflow Tracking & Model Registry"]
        Drift["PSI & KS Drift Monitor"]
    end

    BehSvc <--> RD
    BehSvc <--> PG
    PredSvc --> PG
    AuditSvc --> PG
    MLF -. "Validated & Admin-Approved" .-> Sup
    PG --> Drift
```

### 2.2 Component Responsibilities

| Component | Module Path | Primary Responsibilities |
| :--- | :--- | :--- |
| **Dataset Adapters & Validator** | `ml/data/` | Schema validation, duplicate/null checks, provenance tagging (`public_dataset` vs `simulated_demo`), synthetic demo generator |
| **Preprocessing & Feature Pipeline** | `ml/preprocessing/`, `ml/features/` | Train-fit median/mode imputation, `RobustScaler` + `OrdinalEncoder`, shared causal `CustomerHistoryState` extractor |
| **Training, HPO & Calibration** | `ml/training/` | 6-model Stratified CV + `RandomizedSearchCV` (PR-AUC), SMOTE-in-CV benchmark, Platt sigmoid calibration, artifact bundling |
| **Evaluation & Drift Monitor** | `ml/evaluation/` | Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, Brier, ECE, confusion matrix, PSI & KS distribution drift checks |
| **SHAP & Risk Inference Engine** | `ml/explainability/`, `ml/inference/` | `TreeExplainer` / `LinearExplainer` attributions, composite 0–100 scoring, confidence calculation, reason synthesis |
| **FastAPI API & Security** | `backend/app/api/`, `backend/app/core/` | Async REST endpoints, Pydantic v2 contracts, JWT + RBAC guards, Redis rate limiter, structured JSON logs |
| **Services & Persistence** | `backend/app/services/`, `backend/app/database/`, `backend/app/models/` | Async PostgreSQL connection pooling, Redis cache/state fallback, causal baseline queries, human-gated alerts & audit trail |
| **Interactive FinTech UI** | `dashboard/` | Dark/Light theme styling, 9 operational pages, Plotly interactive charts, authenticated API client |

---

## 3. Database Architecture & PostgreSQL Schema

### 3.1 Entity-Relationship Diagram

```mermaid
erDiagram
    users {
        int id PK
        string email UK
        string full_name
        string hashed_password
        string role
        boolean is_active
        datetime created_at
    }
    customers {
        int id PK
        string customer_code UK
        string home_country
        int tx_count
        float avg_amount
        float max_amount
        float std_amount
        float typical_hour_utc
        json common_devices
        json common_locations
        json common_ip_prefixes
        datetime last_transaction_at
    }
    transactions {
        int id PK
        string transaction_id UK
        int customer_pk FK
        string customer_code
        float amount
        datetime timestamp
        string merchant_id
        string merchant_category
        string payment_method
        string device_info
        string device_type
        string location
        string ip_address
        string status
        boolean is_synthetic_demo
        json engineered_features
    }
    fraud_predictions {
        int id PK
        int transaction_pk FK
        string transaction_id
        string model_name
        string model_version
        float fraud_probability
        boolean is_probability_calibrated
        string calibration_method
        float anomaly_score
        int risk_score
        string risk_category
        boolean is_fraud_predicted
        float prediction_confidence
        json risk_factors
        json shap_explanation
        json behavioural_analysis
    }
    fraud_alerts {
        int id PK
        int transaction_pk FK
        int prediction_pk FK
        string transaction_id
        string customer_code
        int risk_score
        string risk_category
        string status
        boolean requires_human_approval
        int reviewed_by_user_id FK
        text review_notes
        datetime reviewed_at
    }
    models {
        int id PK
        string model_name
        string model_version
        string algorithm
        string model_family
        string imbalance_strategy
        string dataset_name
        boolean is_calibrated
        float decision_threshold
        string approval_status
        string approved_by_email
    }
    model_metrics {
        int id PK
        int model_id FK
        string split_name
        float precision
        float recall
        float f1_score
        float roc_auc
        float pr_auc
        float false_positive_rate
        float brier_score
        float ece
        json confusion_matrix
        json curves
    }
    audit_logs {
        int id PK
        int user_id FK
        string actor_email
        string actor_role
        string action
        string resource_type
        string resource_id
        json details
        string ip_address
    }

    customers ||--o{ transactions : "owns"
    transactions ||--|| fraud_predictions : "scored_by"
    transactions ||--o{ fraud_alerts : "triggers"
    fraud_predictions ||--o{ fraud_alerts : "generates"
    users ||--o{ fraud_alerts : "reviews"
    users ||--o{ audit_logs : "performs"
    models ||--o{ model_metrics : "evaluated_with"
```

### 3.2 PostgreSQL Pooling & Migration Strategy
- **Async Connection Pool:** `pool_size=10`, `max_overflow=20`, `pool_pre_ping=True`, `pool_recycle=1800` via `asyncpg` (with automatic `NullPool` when using `sqlite+aiosqlite` in local/test mode).
- **Indexing:** Composite index `ix_transactions_customer_ts (customer_code, timestamp)` enables sub-millisecond causal history lookbacks; B-tree indexes on `transaction_id`, `risk_score`, `risk_category`, `fraud_alerts.status`, `users.email`, and `audit_logs.created_at`.
- **Schema Governance:** Managed via Alembic (`backend/alembic/versions/6c1602f30e84_initial_schema.py`).

---

## 4. Data Flow & Fraud Detection Workflow

### 4.1 Data Flow Diagram

```mermaid
flowchart LR
    Raw["Raw Datasets or Live Tx Payload"] --> Val["Schema Validation & Cleaning"]
    Val --> Split{"Offline Training or Online Inference?"}

    Split -- "Offline Training" --> Chrono["Chronological Split 60/20/20"]
    Chrono --> CausalOff["Causal Rolling History Extractor"]
    CausalOff --> FitPipe["Train-Only Imputer, RobustScaler & SMOTE-in-CV"]
    FitPipe --> Models6["Train 4 Supervised + 2 Unsupervised Models"]
    Models6 --> Calib["Select by Val PR-AUC & Platt Calibrate"]
    Calib --> Bundle["Save Model Bundle, Reference Stats & MLflow"]

    Split -- "Online Scoring" --> HistLoad["Load Past History from PostgreSQL & Redis"]
    HistLoad --> CausalOn["Compute Exact Same Feature Vector"]
    CausalOn --> Infer["Calibrated Prob + Isolation Forest + SHAP"]
    Infer --> Score["Composite Risk Score (0-100) & Confidence"]
    Score --> Persist["Persist Tx, Prediction, Updated Profile & Audit"]
    Score --> AlertGate{"Risk >= 30 or Fraud Predicted?"}
    AlertGate -- "Yes" --> AlertQ["Create Open Fraud Alert"]
    AlertQ --> Human["Analyst/Admin Review (Simulated Block Only)"]
```

### 4.2 Real-Time Transaction Scoring Sequence

```mermaid
sequenceDiagram
    participant Op as Analyst / API Client
    participant API as FastAPI Route
    participant RL as Redis Rate Limiter
    participant Beh as Behavioural Service
    participant DB as PostgreSQL
    participant ML as FraudInferenceEngine
    participant SHAP as SHAP Explainer

    Op->>API: POST /api/v1/transactions/analyze (JWT)
    API->>RL: Check sliding window quota
    RL-->>API: Allowed + remaining quota
    API->>DB: Check duplicate transaction_id
    API->>Beh: Load history strictly prior to tx.timestamp
    Beh->>DB: Query last 200 prior txs
    Beh->>RL: Read transient tx:state:{customer_id}
    Beh-->>API: CustomerHistoryState (or None if cold-start)
    API->>ML: Predict transaction with history_state
    ML->>ML: Calibrated prob + Isolation Forest anomaly score
    ML->>SHAP: Compute local positive/negative SHAP values
    ML-->>API: Risk score, category, confidence, explanation
    API->>DB: Update customer profile + insert tx, prediction, alert (if >=30), audit_log
    API->>RL: Invalidate analytics:overview & update tx:state:{customer_id}
    API-->>Op: JSON TransactionAnalysisResponse
```

---

## 5. ML Model, Behavioural, SHAP & MLOps Architecture

### 5.1 ML Model Comparison Architecture
- **Supervised Learning:**
  - `LogisticRegression` wrapped inside `imblearn.pipeline.Pipeline([('smote', SMOTE(...)), ('clf', ...)])` so minority oversampling executes exclusively inside each training CV fold.
  - `RandomForestClassifier` (`class_weight="balanced_subsample"`).
  - `XGBClassifier` (`tree_method="hist"`, `eval_metric="aucpr"`, `scale_pos_weight`).
  - `LGBMClassifier` (`class_weight="balanced"`, `verbose=-1`).
- **Unsupervised Learning:**
  - `IsolationForest` (`max_samples <= 2048` for low memory).
  - `LocalOutlierFactor` (`novelty=True`, capped training sample `<= 5,000` normal points for 8 GB RAM efficiency).
- **Metric Priority:** Selected strictly by **Validation PR-AUC** (`average_precision_score`), never raw accuracy. Secondary evaluation reports Precision, Recall, F1, ROC-AUC, FPR, Confusion Matrix, Brier Score, and Expected Calibration Error (ECE).
- **Calibration vs Risk Score Separation:**
  - `fraud_probability` is Platt-calibrated (`CalibratedClassifierCV` with `FrozenEstimator`, `method="sigmoid"`) on the validation split and checked for Brier/ECE calibration error.
  - `risk_score` (`0–100`) combines `0.85 * fraud_probability + 0.15 * anomaly_score` scaled to `0–100`, explicitly documented as an operational composite risk index rather than a pure probability.

### 5.2 Behavioural Analysis Architecture
- `CustomerHistoryState` maintains running count, Welford sum/sum-of-squares, max spend, 30-day rolling timestamp/amount deque, 24h failed-attempt deque, seen device/location/IP-prefix sets, and circular hour sine/cosine averages.
- Cold-start rule: If `prior_tx_count == 0`, `behavioural_analysis_available=False`, deviation flags stay neutral (`0`), baseline fields return `null`, and `prediction_confidence` applies a `0.78x` uncertainty factor.

### 5.3 SHAP Explainability Integration
- `TreeExplainer` attaches to tree-based champions (`RandomForest`, `XGBoost`, `LightGBM`), while `LinearExplainer` supports `LogisticRegression` with `<= 200` background samples.
- Multi-class/3D SHAP arrays are normalized via `_extract_positive_class_shap`, separating `positive_contributions` (risk-increasing) and `negative_contributions` (risk-decreasing). Human-readable summary strings are constructed **exclusively** from features with `shap_value >= 0.015`.

### 5.4 MLflow & Drift Governance
- Uses lightweight SQLite tracking (`sqlite:///mlruns/mlflow.db`) + local artifact storage (`mlruns/artifacts`) to avoid running a heavy separate tracking JVM/Gunicorn stack on 8 GB RAM.
- Logs hyperparameters, CV PR-AUC, test metrics, global SHAP JSON, EDA summary, reference quantiles, and registers `SentinelAI_Fraud_Detector` via `cloudpickle`.
- **Human-Gated Promotion:** Newly evaluated models never auto-deploy; promotion to `approved_active` requires an `admin` role + `confirm_validation_passed=true` + passing the minimum PR-AUC gate (`>= 0.40`).
- **Data Drift:** Live transactions' `engineered_features` are compared against training quantile histograms (`reference_stats.json`) via Population Stability Index (`PSI >= 0.25` -> `DRIFT_DETECTED`, `0.10–0.25` -> `WARNING`) and two-sample Kolmogorov-Smirnov tests.

---

## 6. Redis Caching Strategy

| Key Pattern | Purpose | TTL | Eviction / Fallback |
| :--- | :--- | :---: | :--- |
| `analytics:overview` | Cached aggregated KPIs, risk distribution, and daily trends | `20s` | Explicitly deleted on new analyzed transaction or alert decision |
| `customer:profile:{customer_id}` | Fast read cache of customer historical baseline | `600s` | Refreshed on post-scoring profile upsert |
| `tx:state:{customer_id}` | Transient rolling list of last 50 recent tx snapshots (1h/24h velocity & failed attempts) | `86400s` | Capped to 50 items per customer |
| `ratelimit:{ip}:{auth_hash}` | Sorted-set (`ZSET`) sliding-window API rate limiter (`120 req / 60s`) | `window + 5s` | In-memory sliding list fallback when Redis daemon is offline |

---

## 7. API & Dashboard Architecture

### 7.1 FastAPI Endpoint Matrix
- `POST /api/v1/auth/login`, `POST /api/v1/auth/register` (strictly assigns `viewer`), `GET /api/v1/auth/me`
- `POST /api/v1/transactions/analyze`, `POST /api/v1/transactions/batch` (`admin` / `analyst`)
- `GET /api/v1/transactions`, `GET /api/v1/transactions/{id}` (authenticated)
- `GET /api/v1/fraud/alerts`, `POST /api/v1/fraud/alerts/{alert_id}/decision` (`admin` / `analyst`; `simulated_blocked` requires `confirm_human_approval=true`)
- `GET /api/v1/analytics/overview`, `GET /api/v1/analytics/audit-logs`
- `GET /api/v1/customers`, `GET /api/v1/customers/{customer_id}/behavior`
- `GET /api/v1/models/performance`, `GET /api/v1/models/explainability/global`, `GET /api/v1/models/drift`, `POST /api/v1/models/{model_id}/promote` (`admin` only)
- `GET /api/v1/health` (live checks for DB, Redis, ML engine, and MLflow store)

### 7.2 Streamlit 9-Page Dashboard Architecture
- Central session auth + Dark/Light CSS theme injector (`dashboard/styles.py`) switching semantic colors and Plotly templates (`plotly_dark` / `plotly_white`).
- Typed HTTP wrapper (`dashboard/api_client.py`) ensuring zero direct database access or hardcoded analytics in the frontend.
- 9 dedicated modules: `Overview`, `Live Transaction Monitoring`, `Fraud Detection`, `Transaction History`, `Fraud Alerts`, `Customer Behaviour Analysis`, `Model Performance`, `Explainable AI`, and `System Health`.

---

## 8. Security & Docker Deployment Architecture

### 8.1 Security Controls
- **Authentication:** HS256 JWT tokens with configurable expiry (`ACCESS_TOKEN_EXPIRE_MINUTES=60`); production guard rejects default `SECRET_KEY`.
- **Password Storage:** `bcrypt` salted hashing (12 rounds).
- **RBAC:** `viewer` (read-only), `analyst` (scoring + alert triage), `admin` (all + audit logs + model promotion). Self-registration cannot escalate above `viewer`.
- **Input & Query Safety:** Strict Pydantic v2 field validation (`amount > 0`, valid IP shape, literal enums) + SQLAlchemy parameterized queries.
- **Audit Trail:** Every login, registration, transaction score, alert review, and model promotion persists an immutable `audit_logs` row.

### 8.2 Docker Compose Topology (8 GB Laptop Tuned)
- `postgres:16-alpine` (`5432`) with `pg_isready` healthcheck and persistent named volume.
- `redis:7-alpine` (`6379`) with AOF persistence and `redis-cli ping` healthcheck.
- `backend` (`8000`, `python:3.12-slim`) with `libgomp1` (for LightGBM/XGBoost), mounted `./models` & `./mlruns`, waiting on healthy Postgres & Redis.
- `dashboard` (`8501`, `python:3.12-slim`) configured with `API_BASE_URL=http://backend:8000` and `/_stcore/health` check.

---

## 9. Identified Technical Conflicts & Resolutions

| # | Conflict Identified | Root Cause / Risk | Architectural Resolution |
| :--- | :--- | :--- | :--- |
| 1 | **8 GB RAM vs IEEE-CIS Scale** | `train_transaction.csv` (434 cols) + OHE + SMOTE + RF/LOF can exceed 8 GB RAM on CPU laptops | Downcast dtypes, cap `OrdinalEncoder` instead of wide OHE, limit `LOF` fit subset (`<= 5,000`), use XGBoost `hist` & `n_jobs<=4`, stream/subsample optional on IEEE-CIS |
| 2 | **Public Dataset Schemas vs 10-Field Operational Engine** | `creditcard.csv` lacks customer ID, device, IP, location, and merchant | Explicit `DatasetMetadata.feature_provenance` & `unavailable_operational_fields`; never fabricate missing fields on public datasets |
| 3 | **SMOTE + Time-Series Data Leakage** | Oversampling before CV leaks synthetic minority neighbors; random K-Fold leaks future customer spend into past rows | Chronological train/val/test split + causal past-only features + `ImbPipeline` applying SMOTE strictly inside training CV folds |
| 4 | **Calibration vs Composite Risk Score** | Class-weighted / SMOTE probabilities and unsupervised anomaly scores are uncalibrated | Platt sigmoid calibration evaluated with Brier/ECE for `fraud_probability`; separate `0–100` composite `risk_score` |
| 5 | **SHAP vs Calibrated/Pipeline Wrappers** | `shap.TreeExplainer` rejects `CalibratedClassifierCV` and `imblearn.Pipeline` objects | Extract underlying base estimator for SHAP and explicitly tag `attribution_space: "base_estimator_log_odds"` |
| 6 | **Standard LOF Cannot Score Unseen Data** | Default `LocalOutlierFactor()` only supports transductive `fit_predict` | Instantiate `LocalOutlierFactor(novelty=True)` fit exclusively on normal/training features |
| 7 | **Cold-Start Customer Profiling** | New customers have 0 prior rows, causing false "new device/location" flags if treated as deviations | Explicit `behavioural_analysis_available=False` (`UNAVAILABLE_NO_HISTORY`), neutral deviation flags, `0.78x` confidence factor |
| 8 | **Auto-Deployment & Auto-Blocking Risk** | Automated blocking or model promotion risks high false-positive customer disruption | Enforce `confirm_human_approval=true` for `simulated_blocked` and `admin` + `confirm_validation_passed=true` for model promotion |
| 9 | **Toolchain & Packaging Conflicts (Python 3.12 / MLflow 3.18 / Pydantic v2)** | Python 3.14 lacks full ML wheels; MLflow 3.18 blocks raw `file://` stores and `skops` rejects `CalibratedClassifierCV`/`Tree`; `email-validator` rejects `.local` domains; `ValueError` in Pydantic `ctx` fails `JSONResponse` | Pin Python 3.12; use MLflow SQLite URI + `cloudpickle`; use `.dev` demo emails; serialize validation details with `jsonable_encoder` |

---

## 10. Folder Structure, Dependency List & Development Roadmap

### 10.1 Complete Folder Structure

```text
├── .github/workflows/ci.yml
├── backend/
│   ├── alembic/ (env.py, script.py.mako, versions/)
│   ├── alembic.ini
│   ├── requirements.txt
│   └── app/
│       ├── api/ (deps.py, router.py, routes/{alerts,analytics,auth,customers,health,models_mgmt,transactions}.py)
│       ├── core/ (config.py, logging.py, rate_limit.py, security.py)
│       ├── database/ (init_db.py, redis_client.py, session.py)
│       ├── models/ (entities.py)
│       ├── schemas/ (contracts.py)
│       ├── services/ (audit_service.py, behavioural_service.py, prediction_service.py)
│       └── main.py
├── ml/
│   ├── config.py
│   ├── eda.py
│   ├── requirements.txt
│   ├── data/ (adapters.py, generator.py, schemas.py, validation.py, raw/, processed/)
│   ├── preprocessing/ (cleaner.py)
│   ├── features/ (behavioural.py, pipeline.py)
│   ├── training/ (train_pipeline.py)
│   ├── evaluation/ (drift.py, metrics.py)
│   ├── explainability/ (shap_explainer.py)
│   └── inference/ (risk_engine.py)
├── dashboard/
│   ├── requirements.txt
│   ├── api_client.py
│   ├── styles.py
│   ├── components/ (charts.py)
│   ├── pages/ (overview, live_monitoring, fraud_detection, transaction_history, fraud_alerts, customer_behaviour, model_performance, explainable_ai, system_health)
│   └── app.py
├── docker/ (backend.Dockerfile, dashboard.Dockerfile)
├── docs/ (architecture.md, api_documentation.md)
├── notebooks/ (01_eda_and_model_experiments.ipynb)
├── scripts/ (seed_demo_data.py)
├── tests/ (conftest.py, test_ml_pipeline.py, test_api_integration.py)
├── models/
├── mlruns/
├── docker-compose.yml
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md
```

### 10.2 Core Dependency Stack
- **Backend:** `fastapi>=0.115.0`, `uvicorn[standard]>=0.32.0`, `pydantic>=2.9.0`, `pydantic-settings>=2.6.0`, `email-validator>=2.1.0`, `sqlalchemy>=2.0.35`, `asyncpg>=0.30.0`, `psycopg2-binary>=2.9.10`, `alembic>=1.14.0`, `aiosqlite>=0.20.0`, `redis>=5.2.0`, `PyJWT>=2.9.0`, `bcrypt>=4.2.0`, `python-json-logger>=3.1.0`, `httpx>=0.27.2`.
- **ML & XAI:** `numpy>=1.26.4,<2.3.0`, `pandas>=2.2.3`, `scipy>=1.14.1`, `scikit-learn>=1.5.2`, `xgboost>=2.1.2`, `lightgbm>=4.5.0`, `imbalanced-learn>=0.12.4`, `shap>=0.46.0`, `mlflow>=2.18.0`, `joblib>=1.4.2`, `matplotlib>=3.9.2`, `seaborn>=0.13.2`.
- **Dashboard & Quality:** `streamlit>=1.40.0`, `plotly>=5.24.0`, `pytest>=8.3.3`, `pytest-asyncio>=0.24.0`, `pytest-cov>=6.0.0`, `ruff>=0.7.0`.

### 10.3 Phased Development Roadmap
1. **Phase 1 — Architecture & Planning:** Requirements analysis, conflict resolution, ER/DFD/System diagrams, schema & API contracts, 8 GB RAM sizing.
2. **Phase 2 — ML Data & Feature Pipeline:** Schema validation, dataset adapters, cleaning, causal behavioural extractor, train-fit preprocessing.
3. **Phase 3 — Model Training, Calibration & MLOps:** 6-model CV/HPO (PR-AUC), Platt calibration, SHAP explainability, PSI/KS drift, MLflow registration.
4. **Phase 4 — FastAPI Backend & Persistence:** 8 PostgreSQL tables + Alembic, Redis caching/rate limiting, JWT + RBAC, audit logging, real-time scoring API.
5. **Phase 5 — Streamlit FinTech Dashboard:** Dark/Light themes, 9 operational pages, Plotly interactive gauges/curves/SHAP charts.
6. **Phase 6 — Containerization, Testing & Hardening:** Docker Compose, CI workflow, unit + ASGI integration tests, live end-to-end verification.

### 10.4 Key Architectural Decisions (ADR Summary)
- **ADR-01 (PR-AUC Primary Selection):** Accuracy is misleading under 1–3% fraud prevalence; validation PR-AUC governs model selection, paired with operational FPR caps (`<= 4%`).
- **ADR-02 (Shared Causal Feature Function):** A single pure Python extractor runs inside both offline training and FastAPI serving, eliminating train-serve skew.
- **ADR-03 (SQLite MLflow + Graceful Redis/DB Fallbacks):** Enables zero-friction local execution on an 8 GB Windows laptop while scaling cleanly into full PostgreSQL + Redis containers under Docker Compose.
- **ADR-04 (Human-Gated Actions):** Neither automatic payment blocking nor automatic model promotion is permitted without explicit operator approval and an audit record.
