# SentinelAI System & ML Architecture (`ARCHITECTURE.md`)

SentinelAI is designed as a modular, CPU-friendly financial fraud intelligence platform separating offline anti-leakage ML experimentation from low-latency online transaction scoring, causal behavioural profiling, SHAP attribution, human-in-the-loop alert governance, and interactive visual monitoring.

For phased deep-dives, see [docs/architecture.md](docs/architecture.md), [docs/datasets.md](docs/datasets.md), [docs/features.md](docs/features.md), [docs/explainability.md](docs/explainability.md), [docs/model_lifecycle.md](docs/model_lifecycle.md), and [docs/deployment.md](docs/deployment.md).

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    Op["Analyst / Admin / Viewer"] --> UI["Streamlit Dashboard (:8501)"]
    Ext["External Client / Simulator"] --> API["FastAPI REST API (:8000)"]
    UI -->|"Authenticated HTTP JSON"| API

    subgraph Backend["FastAPI Application (backend/app)"]
        direction TB
        MW["Request Context + Latency + Security Headers Middleware"]
        Auth["HS256 JWT Auth + Bcrypt + RBAC"]
        RL["Sliding-Window Rate Limiter"]
        Routes["20 Versioned Routes (/api/v1)"]
        PredSvc["Prediction & Alert Service"]
        BehSvc["Causal Behavioural Service"]
        MonSvc["Monitoring & Drift Service"]
        AuditSvc["Immutable Audit Logger"]
        MW --> Auth --> RL --> Routes
        Routes --> PredSvc
        Routes --> MonSvc
        PredSvc --> BehSvc
        PredSvc --> AuditSvc
    end

    subgraph ML["ML, Behavioural & XAI Core (ml/)"]
        direction TB
        Feat["Causal CustomerHistoryState Extractor (26 Features)"]
        BaseEst["Calibrated Champion (Random Forest + Platt Sigmoid)"]
        Anom["Isolation Forest Anomaly Detector"]
        Scorer["RiskScorer (0-100 Index, Disclaimer Separated)"]
        Dec["FraudDecisionEngine (Human-Gated Blocking)"]
        SHAP["TreeExplainer / LinearExplainer (Positive + Negative Attributions)"]
        PredSvc -->|"asyncio.to_thread"| Feat
        Feat --> BaseEst --> Scorer --> Dec
        Feat --> Anom --> Scorer
        Feat --> SHAP
    end

    subgraph Infra["Persistence, Cache & MLOps"]
        PG[("PostgreSQL 16 (8 Tables, Alembic)\nLocal Fallback: SQLite aiosqlite")]
        RD[("Redis 7 (Profile Cache, ZSET Rate Limit, 50-Tx State)\nLocal Fallback: In-Memory Store")]
        MLF["MLflow Tracking & Model Registry\n(SentinelAI_Fraud_Detector)"]
    end

    BehSvc <--> PG
    BehSvc <--> RD
    PredSvc --> PG
    AuditSvc --> PG
    MonSvc --> PG
    MLF -. "Admin Approval Gate" .-> BaseEst
```

---

## 2. Repository & Package Structure

| Layer | Directory | Core Modules & Responsibilities |
| :--- | :--- | :--- |
| **API & Backend** | `backend/app/` | `main.py` (lifespan, middleware, error handlers), `api/routes/` (`auth`, `transactions`, `alerts`, `analytics`, `customers`, `models_mgmt`, `health`), `core/` (`config`, `security`, `rate_limit`, `logging`), `database/` (`session`, `repositories`, `redis_client`, `init_db`), `models/entities.py` (8 tables), `schemas/contracts.py`, `services/` |
| **Migrations** | `backend/alembic/` | Schema revisions (`6c1602f30e84` initial 8 tables, `b7edf3be3573` composite indexes, `d81c2f4a9e12` ground-truth feedback columns) |
| **ML & XAI** | `ml/` | `data/` (`adapters`, `generator`, `loader`, `schemas`, `validation`), `preprocessing/` (`cleaner`, `outliers`, `imbalance`, `pipeline_runner`), `features/` (`behavioural`, `engineering`, `pipeline`, `selection`), `training/` (`train_pipeline`, `reporting`), `evaluation/` (`evaluator`, `metrics`, `drift`), `explainability/` (`shap_explainer`, `service`, `visualizations`), `inference/` (`risk_engine`, `scoring`, `decision_engine`, `service`), `mlops/` (`registry`, `monitoring`) |
| **Dashboard** | `dashboard/` | `app.py` (sidebar auth/theme gate), `styles.py` (Dark/Light CSS + KPI badges), `api_client.py` (typed `httpx` wrapper), `components/` (21 Plotly charts & UI widgets), `pages/` (9 operational pages) |
| **Containerization** | `docker/`, `docker-compose.yml` | Multi-stage Dockerfiles (`backend.Dockerfile`, `dashboard.Dockerfile`, `mlflow.Dockerfile`), `backend-entrypoint.sh`, CI workflow (`.github/workflows/ci.yml`) |
| **Quality & Scripts** | `scripts/`, `tests/` | Training/evaluation/XAI/audit/seed CLIs and 15 `pytest` suites (unit, integration, UI `AppTest`, security, concurrency) |

---

## 3. Data Flow & Leakage Prevention Design

```mermaid
flowchart LR
    A["Chronological Dataset Split\n60% Train / 20% Val / 20% Test"] --> B["Causal Prior History Only\n(t_prior < t_tx)"]
    B --> C["Fit Imputer, RobustScaler, OrdinalEncoder & Feature Selector\nSTRICTLY on Train"]
    C --> D["SMOTE Inside StratifiedKFold CV Only\n(ImbPipeline)"]
    D --> E["Validate & Select Champion by Validation PR-AUC"]
    E --> F["Platt Sigmoid Calibration + Calibration Check (Brier/ECE)"]
    F --> G["Save Versioned Bundle + reference_stats.json + MLflow Registry"]
```

- **Shared Train/Serve Feature Parity:** Both offline training (`ml/features/pipeline.py`) and live API scoring (`ml/inference/risk_engine.py`) invoke `compute_behavioural_features_for_tx()` from [`ml/features/behavioural.py`](ml/features/behavioural.py), guaranteeing identical 26-feature semantics.
- **Zero Future-Data Leakage:** Customer behavioural baselines restrict strictly to `Transaction.timestamp < current_timestamp`; customer profile mutation executes strictly **after** model scoring completes.
- **Explicit Cold-Start Handling:** When zero prior transactions exist for a customer ID, `behavioural_analysis_available=false` (`INSUFFICIENT_HISTORY`), deviation indicators remain neutral, and `RiskScorer` applies a `0.78x` confidence multiplier.

---

## 4. Database & Caching Architecture

### PostgreSQL Schema (8 Core Tables)
Managed via SQLAlchemy 2.0 async ORM (`asyncpg`) and Alembic (`psycopg2`):
1. **`users`**: RBAC accounts (`admin`, `analyst`, `viewer`) with bcrypt password hashes.
2. **`customers`**: Materialized customer behavioural baselines (`tx_count`, `avg_amount`, `max_amount`, `std_amount`, `typical_hour_utc`, `common_devices`, `common_locations`, `common_ip_prefixes`).
3. **`transactions`**: Analyzed transactions with unique `transaction_id`, composite index `(customer_code, timestamp)`, engineered feature snapshot (`JSON`), and asynchronous `actual_is_fraud` ground-truth columns.
4. **`fraud_predictions`**: Calibrated `fraud_probability`, composite `risk_score` (`0–100`), `risk_category`, `anomaly_score`, `prediction_confidence`, `risk_factors`, full `shap_explanation` JSON, and `behavioural_analysis` JSON.
5. **`fraud_alerts`**: Medium/High risk queue requiring explicit human review (`open`, `simulated_blocked`, `approved_genuine`, `escalated`, `dismissed`).
6. **`models`**: Versioned ML metadata, dataset provenance, threshold, calibration method, MLflow `run_id`, and governance `approval_status`.
7. **`model_metrics`**: Validation & held-out test metrics (`precision`, `recall`, `f1_score`, `roc_auc`, `pr_auc`, `false_positive_rate`, `brier_score`, `ece`, `confusion_matrix`, `curves`).
8. **`audit_logs`**: Immutable security and decision audit trail recording logins, registrations, transaction scoring, alert dispositions, label feedback, model promotions, and rollbacks.

### Redis Usage & Local Fallback
- **Keys Managed:** `analytics:overview` (`20s` TTL, invalidated on new transaction or alert review), `customer:profile:{customer_id}` (`600s` TTL), `tx:state:{customer_id}` (rolling last 50 transactions, `24h` TTL), `ratelimit:{identity}` (`ZSET` sliding window with unique UUID members to prevent same-millisecond score collisions).
- **Resilient Degraded Mode:** When Redis is unreachable, `RedisService` uses `0.35s` connect timeouts with a `10s` failure reconnect cooldown and transparently falls back to process-local in-memory TTL caching and rate-limiting, reporting `"connected": false, "mode": "in_memory_fallback"` in `GET /api/v1/health`.

---

## 5. Risk Scoring & Decision Governance

| Subsystem | Formula / Policy | Governance Guarantee |
| :--- | :--- | :--- |
| **Calibrated Probability** | `CalibratedClassifierCV` (`sigmoid_platt`) applied to validation-selected supervised champion | Monotonic probability checked via Brier Score and ECE |
| **Composite Risk Score (`0–100`)** | Without history: `0.85 * P(fraud) + 0.15 * anomaly`; With history: `0.72 * P(fraud) + 0.13 * anomaly + 0.15 * behavioural_risk` | Explicitly flagged `risk_score_is_calibrated_probability: false` |
| **Risk Bands** | `0–29`: Low Risk \| `30–69`: Medium Risk \| `70–100`: High Risk | Configurable bounds via `MLConfig` |
| **Decision Gate** | `High Risk` or `P(fraud) >= threshold` -> `RECOMMEND_SIMULATED_BLOCK`; `Medium Risk` -> `FLAG_FOR_HUMAN_REVIEW`; `Low Risk` -> `APPROVE` | `auto_block_executed: false` always; blocking requires `confirm_human_approval=true` |

---

## 6. Containerized Deployment Architecture

`docker-compose.yml` isolates 5 services inside `sentinel_net` sized for CPU-only 8 GB RAM laptops (~3.3 GB combined memory caps):
- `postgres` (`postgres:16-alpine`, `512 MB`)
- `redis` (`redis:7-alpine`, `256 MB`, AOF enabled)
- `mlflow` (custom non-root `mlflow.Dockerfile`, `512 MB`, `mlflow server` on `:5000`)
- `backend` (multi-stage non-root `backend.Dockerfile`, `1536 MB`, runs `alembic upgrade head` via `docker/backend-entrypoint.sh`)
- `dashboard` (multi-stage non-root `dashboard.Dockerfile`, `512 MB`, Streamlit `:8501` waiting on healthy `backend`)
