# SentinelAI — Complete Project Master Guide (Architecture, Design System, Features, Working & Options)

> **Scope & Safety Notice:** This master guide reflects the **latest verified state of the entire SentinelAI codebase**, including the **6-section Stripe/Ramp/Linear-inspired UI/UX redesign** and the **bug-fix & usability hardening pass**. SentinelAI uses **simulated transactions only** (`is_synthetic_demo=true`), makes **zero live banking calls**, and enforces **explicit human approval** for both simulated transaction blocking and ML model promotion/rollback.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Complete Feature Matrix](#2-complete-feature-matrix)
3. [System, Database & ML Architecture (Mermaid Diagrams)](#3-system-database--ml-architecture-mermaid-diagrams)
4. [UI/UX Design System (Stripe / Ramp / Linear Inspired)](#4-uiux-design-system-stripe--ramp--linear-inspired)
5. [End-to-End Working Flows](#5-end-to-end-working-flows)
6. [Consolidated 6-Section Dashboard & All Interactive Options](#6-consolidated-6-section-dashboard--all-interactive-options)
7. [Machine Learning, Preprocessing, Evaluation & SHAP Engine](#7-machine-learning-preprocessing-evaluation--shap-engine)
8. [Adaptive Customer Behavioural Profiling Engine](#8-adaptive-customer-behavioural-profiling-engine)
9. [Risk Scoring & Decision Governance Rules](#9-risk-scoring--decision-governance-rules)
10. [Database Schema (PostgreSQL / SQLite) & Redis Caching](#10-database-schema-postgresql--sqlite--redis-caching)
11. [FastAPI Backend — All 27 Endpoints, Roles & Contracts](#11-fastapi-backend--all-27-endpoints-roles--contracts)
12. [MLOps, MLflow Registry & Production Monitoring](#12-mlops-mlflow-registry--production-monitoring)
13. [Security, RBAC & Seeded Development Credentials](#13-security-rbac--seeded-development-credentials)
14. [Configuration Options & CLI Scripts](#14-configuration-options--cli-scripts)
15. [Docker Compose & GitHub Actions CI/CD](#15-docker-compose--github-actions-cicd)
16. [Bug Fixes & Usability Enhancements Applied](#16-bug-fixes--usability-enhancements-applied)
17. [Complete Folder Structure](#17-complete-folder-structure)
18. [Verified State, Benchmarks, Screenshots & Honest Limitations](#18-verified-state-benchmarks-screenshots--honest-limitations)

---

## 1. Project Overview

**SentinelAI** is a full-stack, CPU-friendly Intelligent Fraud Detection Platform designed to run smoothly on an 8 GB RAM laptop without a GPU. It unifies:

- **6-Algorithm ML & Anomaly Detection Suite:** `Logistic Regression` (SMOTE strictly inside CV), `Random Forest` (Active Champion), `XGBoost`, `LightGBM`, `Isolation Forest`, and `Local Outlier Factor (novelty=True)`.
- **Causal Customer Behavioural Profiling:** Strictly prior-only history (`t_prior < t_current`), rolling velocity windows (`10m` / `1h` / `24h` / `7d` / `30d`), circular timing, device/location/IP novelty, and explicit `INSUFFICIENT_HISTORY` cold-start reporting.
- **Calibrated Probability vs Composite Risk Separation:** Platt Sigmoid (`sigmoid_platt`) probability estimation kept visibly separate from the **`0–100` Composite Risk Score**.
- **Model-Grounded SHAP Explainable AI:** Global mean `|SHAP|` rankings plus per-transaction positive/negative risk driver attributions.
- **Hardened FastAPI Backend (`27` routes):** HS256 JWT auth, `bcrypt` (`rounds=12`), 3-tier RBAC (`viewer`, `analyst`, `admin`), sliding-window rate limiting, SQLAlchemy 2.0 async ORM across `8` domain tables, `3` Alembic migrations, Redis caching with bounded in-memory fallback, and immutable `audit_logs`.
- **Commercial-Grade 6-Section FinTech Console:** Streamlit + Plotly redesigned around Stripe / Ramp / Linear conventions (`#0B1120` dark canvas, `#111827` cards, `#2563EB` accent, `Inter`, `26` inline Lucide SVG icons, Dark/Light themes).
- **MLOps & Container Stack:** MLflow tracking & Model Registry (`SentinelAI_Fraud_Detector`), PSI/KS drift detection (SciPy fallback under Pandas `3.x`), `5`-service `docker-compose.yml`, and GitHub Actions CI/CD.

---

## 2. Complete Feature Matrix

| Pillar | Capabilities Implemented |
| :--- | :--- |
| **Datasets & EDA** | Schema-validated adapters for **Credit Card Fraud (`creditcard.csv`)**, **IEEE-CIS (`train_transaction.csv` + optional `train_identity.csv`)**, and **Operational Synthetic Demo (`operational_transactions_demo`)**. Reports missing values, duplicates, class imbalance, correlations, and distributions in `reports/eda/`. Never fabricates missing public dataset columns. |
| **Preprocessing & Feature Parity** | Chronological `60% / 20% / 20%` split, train-only `LeakageFreeImputer`, `TrainFitOutlierHandler`, `RobustScaler`, unknown-safe `OrdinalEncoder`, `TrainFitFeatureSelector`, SMOTE strictly inside `StratifiedKFold` CV folds, and **26 operational features** shared verbatim between training and live serving. |
| **ML Training & Selection** | `RandomizedSearchCV` (`average_precision`), 3-fold expanding temporal validation, validation-first champion selection (`PR-AUC`, never accuracy), Platt Sigmoid calibration (plus Phase 5 isotonic benchmark), FPR-capped threshold optimization, and versioned joblib bundles. |
| **Behavioural Analysis** | Rolling windows (`10m`, `1h`, `24h`, `7d`, `30d`), spending stats (min/avg/max/std), circular UTC hour mean, daily/weekly frequency, weekend/night ratios, common devices/locations/`/16` IP prefixes, **6 structured risk indicators**, and composite behavioural index (`0–100`). |
| **Risk Scoring & Decisions** | Calibrated `fraud_probability`, unsupervised `anomaly_score`, composite `0–100` `risk_score` (`Low 0–29`, `Medium 30–69`, `High 70–100`), uncertainty-aware `prediction_confidence`, disclaimer flag (`risk_score_is_calibrated_probability: false`), and simulation-only actions (`APPROVE`, `FLAG_FOR_HUMAN_REVIEW`, `RECOMMEND_SIMULATED_BLOCK`). |
| **Explainability (SHAP)** | Global `|SHAP|` importance + signed direction charts, per-transaction `TreeExplainer` bar chart and positive/negative factor rows, plain-English rationale, offline beeswarm/waterfall/contribution PNG reports, and methodological limitations disclosures. |
| **REST API (`27` routes)** | Pydantic v2 validation, standardized JSON error payloads, `X-Request-ID` / `X-Process-Time-Ms` / `X-RateLimit-Remaining`, defensive security headers, CORS, Swagger UI (`/docs`), ReDoc (`/redoc`), and `asyncio.to_thread()` CPU offloading for ML+SHAP. |
| **Persistence & Cache** | `8` PostgreSQL domain tables + `alembic_version`, `3` Alembic migrations, automatic SQLite (`aiosqlite`) fallback (`sentinel_local.db`), Redis profile caching / 50-tx rolling state / ZSET rate limiting with bounded in-memory fallback (`max 10,000` entries + expiry sweep). |
| **6-Section Enterprise UI** | `Overview` (with embedded **Live Transaction Monitoring**), `Transaction Analysis` (5 basic fields + collapsible `Advanced Options` + Batch JSON), `Fraud Alerts` (split **Investigation Drawer**), `Transactions` (forensic audit + search), `Customers` (interactive **profile cards** + baseline evaluator), and `System & Models` (**4 tabs:** `Model Performance`, `Explainable AI`, `Monitoring`, `Model Governance`). |
| **MLOps & Governance** | MLflow experiment tracking & registry aliases (`champion`, `previous_stable`, `rolled_back`), prediction probability histogram, latency percentiles, HTTP error telemetry, delayed ground-truth feedback & live recall/FPR, **PSI & two-sample KS drift monitor**, PR-AUC-sorted governance dropdowns, and Admin-only promotion/rollback gates. |
| **Security & Reliability** | HS256 JWT (`alg=none` rejected), salted `bcrypt` (`rounds=12`, `<=72B`), RBAC (`viewer` forced on self-signup), parameterized ORM, forged-JWT-safe rate-limit buckets, `html.escape()` XSS protection, production startup secret checks, non-root Docker user `sentinel` (`UID 10001`). |
| **Deployment & CI/CD** | Multi-stage Dockerfiles (`backend`, `dashboard`, `mlflow`), `5`-service `docker-compose.yml` (~3.3 GB combined RAM caps), LF-verified `backend-entrypoint.sh`, and `.github/workflows/ci.yml` (Ruff, CI training, Alembic check, Pytest, Docker Buildx builds & smoke tests). |

---

## 3. System, Database & ML Architecture (Mermaid Diagrams)

### 3.1 High-Level Runtime Architecture

```mermaid
flowchart TB
    Op["Operator (Admin / Analyst / Viewer)"] --> UI["Streamlit Enterprise Console (:8501)"]
    Ext["API Client / Simulator"] --> API["FastAPI Backend (:8000 / local :8001)"]
    UI -->|"JWT Bearer JSON (httpx)"| API

    subgraph Backend["FastAPI Application (backend/app)"]
        MW["Middleware: Request ID, Latency, Telemetry, Security Headers"]
        Auth["HS256 JWT Auth + bcrypt + RBAC"]
        RL["Sliding-Window Rate Limiter"]
        Routes["27 Versioned Routes (/api/v1)"]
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
        Feat["Causal CustomerHistoryState Extractor (26 Features)"]
        Champ["Calibrated Champion: Random Forest + Platt Sigmoid"]
        Anom["Isolation Forest Anomaly Detector"]
        Scorer["RiskScorer (0-100 Index)"]
        Dec["FraudDecisionEngine (Human-Gated)"]
        SHAP["TreeExplainer (Global + Local SHAP)"]
        PredSvc -->|"asyncio.to_thread"| Feat
        Feat --> Champ --> Scorer --> Dec
        Feat --> Anom --> Scorer
        Feat --> SHAP
    end

    subgraph Infra["Persistence, Cache & MLOps"]
        PG[("PostgreSQL 16 (8 Tables)\nLocal Fallback: SQLite aiosqlite")]
        RD[("Redis 7 (Cache, 50-Tx State, ZSET RL)\nLocal Fallback: Bounded In-Memory")]
        MLF["MLflow Tracking & Model Registry\n(SentinelAI_Fraud_Detector)"]
    end

    BehSvc <--> PG
    BehSvc <--> RD
    PredSvc --> PG
    AuditSvc --> PG
    MonSvc --> PG
    MLF -. "Admin Approval Gate" .-> Champ
```

### 3.2 Database Entity-Relationship Diagram (`8` Domain Tables)

```mermaid
erDiagram
    USERS ||--o{ AUDIT_LOGS : "records"
    CUSTOMERS ||--o{ TRANSACTIONS : "places"
    TRANSACTIONS ||--|| FRAUD_PREDICTIONS : "scored_by"
    TRANSACTIONS ||--o{ FRAUD_ALERTS : "triggers"
    FRAUD_PREDICTIONS ||--o{ FRAUD_ALERTS : "creates"
    MODELS ||--o{ MODEL_METRICS : "evaluated_with"
    MODELS ||--o{ FRAUD_PREDICTIONS : "version_used"

    USERS {
        int id PK
        string email UK
        string full_name
        string hashed_password
        string role
    }
    CUSTOMERS {
        int id PK
        string customer_id UK
        int tx_count
        float avg_amount
        float max_amount
        float std_amount
        float typical_hour_utc
        json common_devices
        json common_locations
        json common_ip_prefixes
    }
    TRANSACTIONS {
        int id PK
        string transaction_id UK
        string customer_code FK
        float amount
        datetime timestamp
        string merchant_id
        string payment_method
        string device_info
        string location
        string ip_address
        string status
        bool is_synthetic_demo
        bool actual_is_fraud
        json engineered_features
    }
    FRAUD_PREDICTIONS {
        int id PK
        string transaction_id FK
        float fraud_probability
        int risk_score
        string risk_category
        float anomaly_score
        float prediction_confidence
        string prediction_result
        json risk_factors
        json shap_explanation
        json behavioural_analysis
    }
    FRAUD_ALERTS {
        int id PK
        string transaction_id FK
        int risk_score
        string risk_category
        string status
        string reviewed_by
        bool human_approved
        string notes
    }
    MODELS {
        int id PK
        string model_name
        string model_version
        string model_family
        string imbalance_strategy
        float decision_threshold
        string calibration_method
        string approval_status
        string mlflow_run_id
    }
    MODEL_METRICS {
        int id PK
        int model_id FK
        string split_name
        float pr_auc
        float roc_auc
        float f1_score
        float precision
        float recall
        float false_positive_rate
        float brier_score
        float ece
        json confusion_matrix
    }
    AUDIT_LOGS {
        int id PK
        string actor_email
        string actor_role
        string action
        string resource_type
        string resource_id
        json details
    }
```

### 3.3 Offline Anti-Leakage ML Training Pipeline

```mermaid
flowchart LR
    Raw["Dataset Adapter\n(Operational / Credit Card / IEEE-CIS)"] --> Val["Schema Validation & Cleaning\n(Duplicates, Types, Missing Stats)"]
    Val --> Causal["Causal Feature Extraction\n(t_prior < t_current)"]
    Causal --> Split["Chronological Split\n60% Train / 20% Val / 20% Test"]
    Split --> Prep["Fit Imputer, RobustScaler &\nOrdinalEncoder STRICTLY on Train"]
    Prep --> Train["6 Models + RandomizedSearchCV\n(SMOTE inside CV for LogReg only)"]
    Train --> Cal["Champion by Val PR-AUC\n+ Platt Sigmoid Calibration (on Val)"]
    Cal --> Eval["Untouched Test Set Evaluation\n+ Phase 5 Calibration / FP-FN Audit"]
    Eval --> Save["Save Versioned Bundle,\nreference_stats.json & global_shap.json"]
    Save --> Reg["Register in MLflow\n(Manual Admin Approval Gate)"]
```

---

## 4. UI/UX Design System (Stripe / Ramp / Linear Inspired)

Designed for **non-technical banking operators, fraud analysts, and administrators** with calm visual hierarchy, minimal clutter, zero flashy gradients, and crisp vector iconography.

### 4.1 Color Tokens (`dashboard/styles.py`)

| Token | Dark Theme *(Default)* | Light Theme | Usage |
| :--- | :---: | :---: | :--- |
| `bg` | `#0B1120` | `#F8FAFC` | Application viewport canvas |
| `sidebar_bg` | `#0D1424` | `#FFFFFF` | Persistent navigation rail |
| `surface` | `#111827` | `#FFFFFF` | Cards, panels, forms, topbar |
| `surface_alt` | `#182235` | `#F1F5F9` | Inputs, secondary pills, stat chips |
| `border` / `border_strong` | `#1F2937` / `#334155` | `#E2E8F0` / `#CBD5E1` | Hairline 1px framing |
| `text` / `muted` | `#F9FAFB` / `#9CA3AF` | `#0F172A` / `#64748B` | Primary copy and metadata labels |
| `accent` / `accent_hover` | `#2563EB` / `#3B82F6` | `#2563EB` / `#1D4ED8` | Primary buttons, active nav, tabs, brand mark |
| `low` / `medium` / `high` | `#10B981` / `#F59E0B` / `#EF4444` | `#059669` / `#D97706` / `#DC2626` | Risk bands, health dots, SHAP direction |

### 4.2 Typography, Shape & Iconography
- **Font Family:** `Inter` (`400`, `500`, `600`, `700`) with `font-variant-numeric: tabular-nums` on all KPI numbers, currency amounts, scores, and tables (`ui-monospace` reserved strictly for inline code tags).
- **Border Radii & Elevation:** `12px` cards/forms/containers, `10px` list rows/health cells/alerts, `8px` buttons/inputs/nav pills, `999px` semantic badges/status pills; subtle single-layer hairline shadows.
- **26 Inline Lucide SVG Icons (`dashboard/components/icons.py`, zero CDN dependency):**
  `activity`, `alert-triangle`, `arrow-left-right`, `check-circle`, `clock`, `cpu`, `credit-card`, `database`, `dollar-sign`, `file-text`, `gauge`, `info`, `layers`, `layout-dashboard`, `lock`, `map-pin`, `monitor`, `scan-search`, `server`, `shield`, `shield-alert`, `shield-check`, `sliders`, `sparkles`, `users`, `zap`.
- **Streamlit Config (`.streamlit/config.toml`):** `showSidebarNavigation = false`, `gatherUsageStats = false`, `primaryColor = "#2563EB"`.
- **HTML Safety:** `clean_html()` strips indentation and blank lines before `st.markdown(..., unsafe_allow_html=True)` so CommonMark never renders HTML as `<pre><code>` blocks; every dynamic string passes through `html.escape()`.

### 4.3 Reusable UI Component Library (`dashboard/components/ui.py` — `17` Helpers)
`render_section_header`, `render_simulation_notice`, `render_empty_state`, `render_error_state`, `render_alert_banner`, `render_surface_card`, `render_tag_card`, `render_health_strip`, `render_recent_alerts_feed`, `render_dual_score_panel`, `render_top_indicators`, `render_champion_spotlight`, `render_shap_factor_columns`, `render_plotly_chart`, `set_flash`, `render_flash`, `navigate_to`.

### 4.4 Responsive Layout Breakpoints (`dashboard/styles.py`)
- **`> 1280px` (Desktop):** 4-col Overview/Customer KPIs, 4-col Login pillars, 9-chip single-row Champion Spotlight, split Alerts Investigation Drawer.
- **`<= 1280px`:** Champion Spotlight wraps cleanly to 3×3 grid.
- **`<= 1120px` (Tablet / Compact):** Horizontal Streamlit columns wrap to 2-up (`min-width: 185px`), pillar/health/indicator grids switch to 2 columns.
- **`<= 768px` / `<= 560px` (Narrow / Mobile):** Single-column grids for dual-score panel, pillars, indicators, health strip, and KPIs.

---

## 5. End-to-End Working Flows

### 5.1 Real-Time Transaction Scoring Sequence (`POST /api/v1/transactions/analyze`)

```mermaid
sequenceDiagram
    actor Op as Analyst / Admin
    participant UI as Transaction Analysis UI
    participant API as FastAPI Backend
    participant RL as Rate Limiter (Redis/Mem)
    participant DB as Postgres / SQLite
    participant ML as ML + SHAP Engine (CPU Thread)

    Op->>UI: Enter basic fields (+ optional Advanced Options) & click Analyze
    UI->>API: POST /api/v1/transactions/analyze (Bearer JWT)
    API->>RL: Verify JWT + check sliding-window quota
    API->>DB: Verify unique transaction_id (409 if duplicate)
    API->>DB: Query causal prior history (timestamp < tx.timestamp)
    API->>ML: asyncio.to_thread(score + anomaly + behaviour + SHAP)
    ML-->>API: Calibrated Prob, Anomaly, Beh Index, 0-100 Score, SHAP, Decision
    API->>DB: Persist Transaction + FraudPrediction
    API->>DB: Queue FraudAlert (status="open") if Medium/High Risk
    API->>DB: Update Customer baseline AFTER scoring completes
    API->>DB: Append immutable AuditLog entry
    API->>RL: Invalidate analytics:overview & customer:profile cache
    API-->>UI: 200 OK JSON verdict
    UI->>UI: Rotate fresh Transaction ID + queue flash banner + rerun
    UI-->>Op: Show Dual Score, Top 3 Indicators, Gauge, Behaviour & SHAP
```

### 5.2 Other Core Workflows
1. **Batch Chronological Scoring (`POST /api/v1/transactions/batch`):** Validates `1–200` items, rejects intra-batch duplicate IDs upfront (`422`), sorts chronologically by `timestamp` so earlier items update causal state before later items.
2. **Human-Gated Alert Investigation:** Medium/High Risk or flagged txns spawn `fraud_alerts` (`status="open"`, `auto_block_executed=false`). Analysts/Admins investigate in the split drawer (`Details`, `SHAP`, `Customer History`, `Decision`). `simulated_blocked` strictly requires `confirm_human_approval=true` (`400` otherwise).
3. **Human-Gated Model Governance:** `analyst`/`admin` queues validated candidates (`PR-AUC >= 0.40`, `ROC-AUC >= 0.55`, supervised `Recall >= 0.40`) into `pending_approval`. Only `admin` can promote (`confirm_validation_passed=true`) or roll back (`confirm_rollback=true` + required `reason`), syncing MLflow aliases (`champion` / `previous_stable` / `rolled_back`) and writing `audit_logs`.
4. **Delayed Ground-Truth Feedback & Drift:** Record verified chargeback / genuine outcomes via `POST /api/v1/models/monitoring/feedback` (`/batch` for `1–500`). Live distributions (`>= 15` txns) are checked against `models/reference_stats.json` via PSI (`>= 0.25` triggers `HIGH` alert) and two-sample KS test (`p < 0.05`).

---

## 6. Consolidated 6-Section Dashboard & All Interactive Options

Previous **9 separate pages** were consolidated into **6 clean primary sections** (`dashboard/app.py`).

### Global Shell & Sidebar Controls
- **Brand Lockup** + **Theme Radio** (`Dark` default / `Light`)
- **Operator Sign-In Form** (prefilled dev Admin form + collapsed **`Demo Accounts & Roles`** expander with all 3 roles & passwords) OR **Profile Card** (initials avatar, name, email, role badge, `Sign Out`)
- **6-Section Navigation Radio** (supports programmatic quick-jump via `navigate_to()`) + **Simulation Mode** note
- **Slim Top Utility Header Bar:** `SentinelAI / <Section>`, persistent amber **`Simulation Mode`** pill, live API status dot (`API Healthy · Redis` / `API Healthy · Local Cache` / `Wrong Backend Port` / `API Degraded` / `API Unreachable`), role pill, active theme badge
- **One-Shot Flash Banner (`render_flash()`):** Preserves success/warning confirmations across `st.rerun()`
- **Unauthenticated Welcome View:** Calm 4-column enterprise capability overview + sign-in instruction banner

### All 6 Primary Sections

| # | Section & Source | Absorbed Legacy Pages | Controls, Views & Interactive Options | Role Gates |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Overview** ([overview.py](dashboard/pages/overview.py)) | `Overview` + `Live Transaction Monitoring` | Simulation banner; 3 quick-action buttons (**`Analyze a Transaction`**, **`Review Fraud Alerts`**, **`Explore Customers`**); **4 major KPI cards** (`Total Transactions`, `Flagged Fraud`, `Fraud Exposure`, `Avg Risk Score`); **4-cell Health Strip**; `Transaction Activity & Volume ($)` + `Fraud Risk Distribution` donut; **Recent Fraud Alerts** list + `Fraud Trends`; embedded **Live Transaction Monitoring** (`Simulated Batch Size` slider `3–20`, `Send Simulated Batch`, `Refresh Feed`, Live Risk Timeline, 20-row feed table); collapsible secondary breakdown charts (`Risk Score Histogram`, `Payment Rails`, `Hourly Activity`, `Merchant Categories`). | Stream launch: `analyst`/`admin` |
| **2** | **Transaction Analysis** ([fraud_detection.py](dashboard/pages/fraud_detection.py)) | `Fraud Detection` | **2 Tabs:** (a) **Single Transaction** — 3 scenario presets (`Normal Purchase`, `Account Takeover`, `Cold-Start Customer`), **5 basic fields** (`Transaction ID` auto-rotated after submit, `Customer ID`, `Amount`, friendly `Payment Method`, `Merchant ID`), active advanced summary caption, collapsible **`Advanced Options`** (`Device`, `Location`, `IP Address`, `Failed Attempts (24h)`), structured verdict (**Dual Score Panel** separating Fraud Probability from `0–100` Composite Risk Score, 4 assessment KPIs, **Top 3 Risk Indicators**, risk gauge, Behavioural Insights card + full breakdown expander, SHAP chart & driver rows, Recommended Action); (b) **Batch JSON Scoring** with **`Load 2-Transaction Example (Normal + Suspicious)`** button. | `analyst`/`admin` only (read-only banner for `viewer`) |
| **3** | **Fraud Alerts** ([fraud_alerts.py](dashboard/pages/fraud_alerts.py)) | `Fraud Alerts` | Full-queue search (`limit=500` when searching TXN ID / customer / reason), friendly `Alert Status` filter (`All Statuses`, `Open`, `Blocked (Simulated)`, `Approved Genuine`, `Escalated`, `Dismissed`), `Risk Tier` filter, `Page Size` (`25`/`50`/`100`), 4 queue KPIs, pagination, **Master-Detail Split Layout** (Alert table + **Investigation Drawer** with 4 tabs: **`Details`**, **`SHAP`**, **`Customer History`**, **`Decision`** using plain-English labels & mandatory human-approval checkbox for blocking). | Decision form: `analyst`/`admin` |
| **4** | **Transactions** ([transaction_history.py](dashboard/pages/transaction_history.py)) | `Transaction History` | `Quick Search` (TXN ID / merchant / location / customer, `limit=500` when active), `Customer ID`, `Risk Category`, `Prediction Filter`, `Page Size` (`25`/`50`/`100`/`250`), server-side pagination, formatted table (`$amount`, `ProgressColumn` risk, UTC time, checkboxes), **Forensic Inspector** (Dual Score Panel, gauge, metadata card, behavioural deviations, SHAP chart & drivers). | All authenticated |
| **5** | **Customers** ([customer_behaviour.py](dashboard/pages/customer_behaviour.py)) | `Customer Behaviour Analysis` | Profile dropdown + manual Customer ID lookup (tests `INSUFFICIENT_HISTORY` cold-start), **4 clickable Customer Profile Cards** (`View Profile` buttons), 4 KPIs (`Transactions`, `Average Spending`, `Maximum Spending`, `Typical Hour` in `HH:MM UTC`), `Common Devices`, `Common Locations & IPs`, `Rolling Windows & Patterns`, `Spending Trend` & `Activity by Hour (UTC)` charts, transaction history table, and **Test Behavioural Risk Indicators (Non-Persisting)** expander. | All authenticated |
| **6** | **System & Models** ([system_models.py](dashboard/pages/system_models.py)) | `Model Performance` + `Explainable AI` + `System Health` | **4 Tabs:** (1) **`Model Performance`** (9-chip Champion Spotlight, dataset banner, benchmark table, PR/ROC curves, confusion matrix selector, SMOTE CV, EDA summary, **`Plain-English Metric Guide`**); (2) **`Explainable AI`** (global `|SHAP|` & signed impact charts, limitations expander, per-transaction SHAP inspector); (3) **`Monitoring`** (4 infra KPIs, compact drift/latency banners, telemetry KPIs, probability histogram, latency percentiles, delayed ground-truth recall/FPR + feedback form, HTTP status & dispositions, PSI/KS drift chart & table with `ks_p_value` formatted, immutable audit logs); (4) **`Model Governance`** (PR-AUC-sorted candidate/promote/rollback dropdowns with human confirmation gates, MLflow Registry versions & tracked runs chart/table). | Feedback & Audit: `analyst`/`admin`; Stage: `analyst`/`admin`; Promote/Rollback: `admin` |

### All 21 Plotly Chart Builders (`dashboard/components/charts.py`)
`build_risk_gauge`, `build_fraud_trends_chart`, `build_transaction_volume_chart`, `build_risk_distribution_chart`, `build_risk_score_histogram`, `build_payment_method_chart`, `build_hourly_activity_patterns_chart`, `build_merchant_category_patterns_chart`, `build_live_risk_timeline`, `build_shap_local_chart`, `build_global_shap_chart`, `build_shap_direction_chart`, `build_confusion_matrix_chart`, `build_precision_recall_comparison_chart`, `build_pr_curves_chart`, `build_roc_curves_chart`, `build_customer_spending_trajectory`, `build_drift_psi_chart`, `build_prediction_distribution_chart`, `build_latency_percentiles_chart`, `build_mlflow_comparison_chart` *(+ 1 inline UTC hour histogram on `Customers`).*

---

## 7. Machine Learning, Preprocessing, Evaluation & SHAP Engine

### 7.1 Supported Dataset Tracks (`ml/data/`)
- **`operational` (`OperationalDemoDatasetAdapter`):** `operational_transactions_demo` (`20,000` cleaned rows, `2.8%` fraud, realistic attack typologies).
- **`creditcard` (`CreditCardDatasetAdapter`):** `Time`, `V1..V28`, `Amount`, `Class`. Unavailable operational fields recorded explicitly (never fabricated). Fallback EDA: `12,012` rows (`0.4412%` fraud).
- **`ieee_cis` (`IEEECISDatasetAdapter`):** `train_transaction.csv` + optional `train_identity.csv`. Preserves real high-missingness patterns (up to `74.455%` missing `R_emaildomain` in `12,010`-row fallback EDA, `3.4971%` fraud).

### 7.2 Exact 26 Operational Serving Features (`ml/config.py`)
- **23 Numeric Features** (median imputation + `RobustScaler`):
  - *Transaction & Cyclical Time (8):* `amount`, `tx_amount_log`, `hour_of_day`, `day_of_week`, `is_weekend`, `is_night_tx`, `hour_sin`, `hour_cos`
  - *Causal Customer Spending (6):* `has_customer_history`, `prior_tx_count`, `amount_vs_customer_avg_ratio`, `amount_zscore_customer`, `amount_exceeds_customer_max`, `spending_velocity_ratio_7d_vs_30d`
  - *Velocity & Failures (4):* `tx_count_last_1h`, `tx_count_last_24h`, `time_since_last_tx_hours`, `failed_attempts_last_24h`
  - *Device, Timing & Geo Novelty (5):* `is_new_device`, `is_new_location`, `is_new_ip_prefix`, `is_unusual_hour`, `is_international_ip_mismatch`
- **3 Categorical Features** (mode imputation + unknown-safe `OrdinalEncoder`): `payment_method`, `merchant_category`, `device_type`.

### 7.3 Benchmarked Model Performance (`models/model_comparison.json`, Version `v20261218.091119`, Untouched Test `N=4,000`, `145` Positives)

| Model | Family | Strategy | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 | Precision | Recall | Test FPR | Train Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(Champion)* | Supervised | Class Weighting + Platt Sigmoid | **0.97231** | **0.98373** | **0.99857** | 0.95105 | 0.96454 | 0.93793 | 0.00130 | 23.58 |
| XGBoost | Supervised | Class Weighting | 0.96926 | 0.98170 | 0.99807 | 0.94915 | 0.93333 | **0.96552** | 0.00259 | 8.02 |
| LightGBM | Supervised | Class Weighting | 0.97197 | 0.98042 | 0.99676 | **0.95439** | **0.97143** | 0.93793 | **0.00104** | 5.43 |
| Logistic Regression | Supervised | SMOTE (inside CV) | 0.90467 | 0.97046 | 0.99841 | 0.90476 | 0.89262 | 0.91724 | 0.00415 | 3.02 |
| Isolation Forest | Unsupervised | Anomaly Detection | 0.88905 | 0.92994 | 0.99492 | 0.83986 | 0.86765 | 0.81379 | 0.00467 | 3.91 |
| Local Outlier Factor | Unsupervised | Novelty Detection (`novelty=True`) | 0.54227 | 0.44834 | 0.88005 | 0.34697 | 0.22747 | 0.73103 | 0.09339 | 0.63 |

- **Champion Calibrated Test (`sigmoid_platt`, threshold `0.3775`):** Brier `0.00306` | ECE `0.00645` | `TN=3850, FP=5, FN=9, TP=136`.
- **SMOTE 5-Fold CV (`Logistic Regression`):** Mean PR-AUC `0.94533`, ROC-AUC `0.99506`, F1 `0.87421`, Recall `0.91824`, Precision `0.83461`.
- **Phase 5 Isotonic Calibration Study:** Test Brier `0.00249` | ECE `0.00215` (76% ECE reduction vs uncalibrated `0.00912`).
- **Top Global Mean `|SHAP|` Drivers (`models/global_shap_importance.json`):** `is_international_ip_mismatch` (`0.11948`), `merchant_category` (`0.08770`), `amount_vs_customer_avg_ratio` (`0.06420`), `amount` (`0.04304`), `tx_amount_log` (`0.04161`), `amount_zscore_customer` (`0.04014`).
- **SHAP Limitation:** `TreeExplainer` explains the base `RandomForestClassifier` probability space prior to Platt calibration and anomaly/behavioural blending.

---

## 8. Adaptive Customer Behavioural Profiling Engine

Implemented in [`ml/features/behavioural.py`](ml/features/behavioural.py) (`t_prior < t_current` strictly):
- **History Status:** `INSUFFICIENT_HISTORY` (`0` prior txns, explicit unavailable notice), `LIMITED_HISTORY` (`1–2`), `SUFFICIENT_HISTORY` (`>= 3`).
- **Rolling Windows:** `10m`, `1h`, `24h`, `7d`, `30d`.
- **6 Structured Risk Indicators (max composite score `100`):**
  1. `unusual_transaction_amount` (`ratio >= 3.0`, exceeds max `*1.05`, or `z >= 3.0`) — `16` / `25` pts
  2. `unusual_transaction_timing` (circular distance `>= 5h` or unusual night tx) — `14` / `18` pts
  3. `new_device_usage` (unseen device; `bot_emulator` escalates to high) — `15` / `20` pts
  4. `unusual_transaction_location` (new location, cross-border mismatch, or new IP prefix) — `8` / `15` / `22` pts
  5. `rapid_repeated_transactions` (`<= 5 min` gap, `>= 2` in `10m`/`1h`, or `>= 6` in `24h`) — `14` / `20` pts
  6. `sudden_spending_change` (`7d vs 30d` velocity `>= 2.5x`, `amt_vs_7d >= 3.0`, or change `>= 200%`) — `14` / `20` pts
  - *Failed attempts bonus:* `min(failed_attempts_last_24h * 5, 15)`

---

## 9. Risk Scoring & Decision Governance Rules

- **Composite Risk Score (`0–100`):**
  - *With history:* `round(100 * (0.72 * P_fraud + 0.13 * Anomaly + 0.15 * BehScore/100))`
  - *Cold start:* `round(100 * (0.85 * P_fraud + 0.15 * Anomaly))`
- **Risk Bands:** `0–29` Low Risk | `30–69` Medium Risk | `70–100` High Risk *(explicitly flagged `risk_score_is_calibrated_probability: false`)*.
- **Confidence:** `clip((0.65 * |2p - 1| + 0.35 * (1 - |p - anom|)) * hist_factor, 0.15, 0.99)` (`hist_factor=0.78` on cold start); bands `>=0.80` High, `0.55–0.79` Moderate, `<0.55` Low.
- **Decision Actions (`auto_block_executed` is ALWAYS `false`):**
  - `P(fraud) >= threshold` OR `risk_score >= 70` → `Fraud` / `RECOMMEND_SIMULATED_BLOCK` (requires human approval)
  - Not flagged AND `risk_score >= 30` → `Suspicious` / `FLAG_FOR_HUMAN_REVIEW` (requires human approval)
  - Otherwise → `Genuine` / `APPROVE`

---

## 10. Database Schema (PostgreSQL / SQLite) & Redis Caching

- **ORM & Migrations:** SQLAlchemy 2.0 async (`asyncpg` / `aiosqlite`) + `3` Alembic revisions (`6c1602f30e84` initial 8 tables, `b7edf3be3573` composite indexes, `d81c2f4a9e12` ground-truth feedback columns).
- **8 Domain Tables:** `users`, `customers`, `transactions`, `fraud_predictions`, `fraud_alerts`, `models`, `model_metrics`, `audit_logs` (+ `alembic_version`).
- **Redis Keys (`backend/app/database/redis_client.py`):** `analytics:overview` (`20s` TTL), `customer:profile:{id}` (`600s` TTL), `tx:state:{id}` (rolling last 50 txns, `24h` TTL), `ratelimit:{identity}` (`ZSET` sliding window with UUID members). Falls back cleanly to a bounded in-memory cache/limiter (`max 10,000` entries + expiry sweeps).

---

## 11. FastAPI Backend — All 27 Endpoints, Roles & Contracts

Base Path: `/api/v1` · Swagger: `/docs` · ReDoc: `/redoc`

| # | Method | Path | Min Role | Summary |
| :-: | :-: | :--- | :-: | :--- |
| 1 | `GET` | `/health` | Public | Live probe of DB, Redis, ML engine & MLflow store |
| 2 | `POST` | `/auth/login` | Public | Email/password JSON login → HS256 JWT |
| 3 | `POST` | `/auth/token` | Public | Hidden OAuth2 form route for Swagger UI |
| 4 | `POST` | `/auth/register` | Public | Self-register (forced `viewer`, password `8–72` UTF-8 bytes) |
| 5 | `GET` | `/auth/me` | `viewer` | Current authenticated user & role |
| 6 | `POST` | `/transactions/analyze` | `analyst` | Real-time scoring + behaviour + SHAP + persistence + alert |
| 7 | `POST` | `/transactions/batch` | `analyst` | Chronological batch scoring (`1–200` items, unique IDs) |
| 8 | `GET` | `/transactions` | `viewer` | Paginated transactions (`limit<=500`, `offset`, filters) |
| 9 | `GET` | `/transactions/{transaction_id}` | `viewer` | Full forensic transaction, SHAP & behavioural report |
| 10 | `GET` | `/fraud/alerts` | `viewer` | Paginated alerts (`limit<=500`, `status`, `risk_category`) |
| 11 | `POST` | `/fraud/alerts/{alert_id}/decision` | `analyst` | Alert disposition (`confirm_human_approval=true` for blocking) |
| 12 | `GET` | `/analytics/overview` | `viewer` | Aggregated KPIs, risk dist, trends & rail breakdown |
| 13 | `GET` | `/analytics/audit-logs` | `analyst` | Immutable security & decision audit trail |
| 14 | `GET` | `/customers` | `viewer` | Profiled customers directory |
| 15 | `GET` | `/customers/{customer_id}/behavior` | `viewer` | Baseline profile (`as_of` cutoff supported) |
| 16 | `POST` | `/customers/{customer_id}/behavior/evaluate` | `viewer` | Non-mutating candidate behavioural evaluation |
| 17 | `GET` | `/models/performance` | `viewer` | Benchmarks, curves, SMOTE CV, dataset metadata & EDA |
| 18 | `GET` | `/models/explainability/global` | `viewer` | Held-out global mean `|SHAP|` importance & limitations |
| 19 | `GET` | `/models/drift` | `viewer` | Live PSI & KS feature drift vs `reference_stats.json` |
| 20 | `GET` | `/models/monitoring` | `viewer` | Prediction dist, drift, latency, errors & labeled recall/FPR |
| 21 | `POST` | `/models/monitoring/feedback` | `analyst` | Record single verified delayed ground-truth label |
| 22 | `POST` | `/models/monitoring/feedback/batch` | `analyst` | Record batch ground-truth labels (`1–500`) |
| 23 | `GET` | `/models/mlflow/runs` | `viewer` | Query MLflow experiment runs |
| 24 | `GET` | `/models/mlflow/registry` | `viewer` | Query `SentinelAI_Fraud_Detector` versions & aliases |
| 25 | `POST` | `/models/{model_id}/submit-approval` | `analyst` | Stage candidate into `pending_approval` (metric gates enforced) |
| 26 | `POST` | `/models/{model_id}/promote` | `admin` | Promote to `approved_active` (`confirm_validation_passed=true`) |
| 27 | `POST` | `/models/{model_id}/rollback` | `admin` | Safe rollback (`confirm_rollback=true` + required `reason`) |

---

## 12. MLOps, MLflow Registry & Production Monitoring

- **Tracking URI:** `sqlite:///./mlruns/mlflow.db` locally (`http://mlflow:5000` in Docker Compose).
- **Experiment / Model:** `SentinelAI-Fraud-Detection` (`21` runs, `2` experiments) / `SentinelAI_Fraud_Detector` (`2` registered versions).
- **Drift Engine (`ml/evaluation/drift.py`):** Emits `psi`, `ks_statistic`, `ks_p_value`, `ref_mean`, `live_mean`, `status`. Automatically falls back to SciPy (`scipy_psi_ks_fallback`) when `evidently==0.7.23` fails import under `pandas==3.1.2`.

---

## 13. Security, RBAC & Seeded Development Credentials

- **Controls:** HS256 JWT (`alg=none` rejected), `bcrypt` (`rounds=12`, `<=72` UTF-8 bytes), 3-tier RBAC, parameterized SQLAlchemy ORM, forged-JWT-safe rate-limit buckets, `html.escape()` XSS protection, defensive HTTP headers (`nosniff`, `DENY`, `no-referrer`, `no-store`), startup secret enforcement in `ENVIRONMENT=production`, `pip-audit` `166` packages `0` known CVEs, AST scan `0` unsafe calls.
- **Seeded Local Accounts (`backend/app/core/config.py`, disable via `SEED_DEMO_USERS=false`):**

| Role | Email | Default Dev Password | Permissions |
| :--- | :--- | :--- | :--- |
| **Admin** | `admin@sentinelai.dev` | `SentinelAdmin!2026` | Full access (promote/rollback models, alerts, scoring, audit logs) |
| **Analyst** | `analyst@sentinelai.dev` | `SentinelAnalyst!2026` | Score txns, triage alerts, submit ground-truth labels, stage candidates |
| **Viewer** | `viewer@sentinelai.dev` | `SentinelViewer!2026` | Read-only dashboards, history, metrics, SHAP & monitoring |

---

## 14. Configuration Options & CLI Scripts

### Key Environment Variables (`.env.example`)
`ENVIRONMENT`, `SECRET_KEY`, `JWT_ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES`, `DATABASE_URL`, `SYNC_DATABASE_URL`, `DB_POOL_SIZE` (`10`), `DB_MAX_OVERFLOW` (`20`), `REDIS_URL`, `RATE_LIMIT_REQUESTS` (`120`), `RATE_LIMIT_WINDOW_SECONDS` (`60`), `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `ACTIVE_MODEL_NAME`, `MODEL_ARTIFACTS_DIR`, `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` (`2`), `API_BASE_URL`, `CORS_ORIGINS`, `DEMO_MODE`, `SEED_DEMO_USERS`.

### CLI Scripts (`scripts/`)
- `python -m scripts.run_eda --dataset {creditcard,ieee_cis,operational,all} --n-synthetic 12000 [--strict-raw]`
- `python -m scripts.run_preprocessing --dataset {operational,creditcard,ieee_cis,all} --n-synthetic 12000 --max-features 25`
- `python -m scripts.train_models --dataset {operational,creditcard,ieee_cis} [--path] [--identity-path] --n-synthetic 20000 --cv-folds 5 [--strict-raw]`
- `python -m scripts.evaluate_models --dataset operational --n-synthetic 20000 --max-fpr 0.03 --min-recall 0.85`
- `python -m scripts.run_explainability`
- `python -m scripts.seed_demo_data` *(120 simulated demo txns through live engine)*
- `python -m scripts.run_quality_audit`

### Local Launch Commands
```powershell
# Backend API (use --port 8001 if another app occupies port 8000)
D:\sentinel_venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8001

# Redesigned Dashboard (:8501)
$env:API_BASE_URL="http://127.0.0.1:8001"
D:\sentinel_venv\Scripts\streamlit.exe run dashboard/app.py --server.port 8501 --server.headless true
```

---

## 15. Docker Compose & GitHub Actions CI/CD

- **`docker-compose.yml` (`5` services on `sentinel_net`):** `postgres` (`postgres:16-alpine`, `512m`), `redis` (`redis:7-alpine`, `256m`, AOF), `mlflow` (`mlflow.Dockerfile`, `512m`), `backend` (`backend.Dockerfile`, multi-stage non-root, `1536m`, runs Alembic via `backend-entrypoint.sh`), `dashboard` (`dashboard.Dockerfile`, multi-stage non-root, `512m`).
- **Launch:** `cp .env.example .env && docker compose up --build`
- **CI (`.github/workflows/ci.yml`):** `lint-and-test` (Python `3.12`, LF check, Ruff, lightweight 4k-row train, Alembic upgrade check, full Pytest) → `docker-validation` (`docker compose config --quiet`, Buildx builds + import smoke tests for all 3 images).

---

## 16. Bug Fixes & Usability Enhancements Applied

1. **Duplicate `Transaction ID` (`409`) fix:** Auto-rotates `Transaction ID` after every successful scoring while keeping user-edited fields intact.
2. **Swallowed `st.success()` banners fixed:** Added `set_flash()` / `render_flash()` so confirmations survive `st.rerun()` across Overview, Transaction Analysis, Fraud Alerts, Monitoring, and Model Governance.
3. **`ks_p_value` typo fixed:** Corrected drift table `column_config` from `"ks_pvalue"` to `"ks_p_value"` matching `ml/evaluation/drift.py`.
4. **Governance dropdown sorting fixed:** Sorted candidate/promote/rollback dropdowns by **Test `PR-AUC` descending** (showing `PR-AUC`, `F1`, and status) so `LOF` no longer appears first.
5. **Wrong-backend port detection:** Added unauthenticated `health()` probe checking `app_name == "SentinelAI"` to prevent silent `401` sign-in confusion when another app occupies port `8000`.
6. **Full-queue search:** Alert and Transaction search boxes query up to `500` records when active instead of filtering only the displayed 50-row page.
7. **Operator simplicity:** One-click Overview buttons (`navigate_to()`), clickable **`View Profile`** customer cards, friendly labels (`Credit Card`, `Block Transaction (Simulated)`), active `Advanced Options` summary caption, **`Load 2-Transaction Example`** batch loader, **`Plain-English Metric Guide`**, and **`Demo Accounts & Roles`** expander.
8. **Earlier Audit Fixes:** `ml/evaluation/evaluator.py:498` signature fix, lazy `matplotlib`/`seaborn` imports for slim Docker backend, bounded Redis fallback sweep (`10,000` cap), `.scalars().first()` + `init_db.py` active-model guard, `pd.to_datetime(..., format="ISO8601", utc=True)`.

---

## 17. Complete Folder Structure

```text
fraud detection system/
├── backend/
│   ├── alembic/                    # 3 Alembic migrations + env.py
│   └── app/
│       ├── api/routes/             # alerts, analytics, auth, customers, health, models_mgmt, transactions (27 routes)
│       ├── core/                   # config, logging, rate_limit, security
│       ├── database/               # init_db, redis_client, repositories, session
│       ├── models/entities.py      # 8 SQLAlchemy ORM tables
│       ├── schemas/contracts.py    # Pydantic v2 contracts
│       ├── services/               # audit, behavioural, monitoring, prediction
│       └── main.py                 # Lifespan, middleware, error handlers
├── ml/
│   ├── config.py                   # 26 features, risk thresholds, paths
│   ├── data/                       # adapters, generator, loader, schemas, validation
│   ├── preprocessing/              # cleaner, outliers, imbalance, pipeline_runner
│   ├── features/                   # behavioural (causal engine), engineering, pipeline, selection
│   ├── training/                   # train_pipeline, reporting (lazy plots)
│   ├── evaluation/                 # evaluator, metrics, drift (PSI/KS + Evidently hook)
│   ├── explainability/             # shap_explainer, service, visualizations
│   ├── inference/                  # risk_engine, scoring, decision_engine, service
│   └── mlops/                      # registry, monitoring
├── dashboard/
│   ├── app.py                      # 6-section router, top utility bar, auth gate, flash banners
│   ├── styles.py                   # Stripe/Ramp/Linear Dark & Light CSS tokens + clean_html()
│   ├── api_client.py               # Typed httpx client with HTTP remediation hints
│   ├── components/
│   │   ├── icons.py                # 26 inline Lucide SVG icons
│   │   ├── ui.py                   # 17 reusable enterprise UI widgets
│   │   └── charts.py               # 21 compact Plotly chart builders
│   └── pages/                      # overview, fraud_detection, fraud_alerts, transaction_history,
│                                   # customer_behaviour, system_models (+ tab helpers: model_performance,
│                                   # explainable_ai, system_health, live_monitoring)
├── docker/                         # backend/dashboard/mlflow Dockerfiles + backend-entrypoint.sh
├── .github/workflows/ci.yml        # GitHub Actions CI/CD
├── .streamlit/config.toml          # showSidebarNavigation=false, primaryColor=#2563EB
├── models/                         # Active bundle, 6 joblibs, SHAP/comparison/reference JSONs
├── reports/                        # EDA, evaluation, explainability & quality audit metrics
├── docs/                           # Phase docs, audits & 10 live screenshots
├── scripts/                        # 7 CLI scripts
├── tests/                          # 15 pytest suites (71 tests)
├── docker-compose.yml / .env.example
└── SENTINELAI_COMPLETE_GUIDE.md    # This master document
```

---

## 18. Verified State, Benchmarks, Screenshots & Honest Limitations

### Live SQLite Database Snapshot (`sentinel_local.db`)
- `users`: **`3`** | `customers`: **`12`** | `transactions`: **`131`** | `fraud_predictions`: **`131`**
- `fraud_alerts`: **`46`** (`open`) | `models`: **`12`** (`id=8`, `Random Forest v20261218.091119`, `approved_active`) | `model_metrics`: **`24`** | `audit_logs`: **`158`** | `alembic_version`: **`1`**

### Verified Tests & Runtime Benchmarks
- **Full Test Suite:** `pytest -q --tb=short` → **`71 passed, 31 warnings, 0 failed` (`308.95s`)** across all `15` test suites.
- **Lint:** `ruff check backend ml dashboard scripts tests` → **`All checks passed!` (`exit 0`)**.
- **CPU Runtime (`reports/quality_audit_metrics.json`):** ML+SHAP mean `298.73 ms` (`P95 341.72 ms`), FastAPI `POST /transactions/analyze` mean `390.74 ms` (`P95 445.02 ms`), `GET /transactions` mean `73.21 ms`, RSS memory `250.74 MiB`.
- **Unseen-Seed Check (`seed=999`, `10` fraud / `10` genuine):** Caught **`8/10`** fraud (`prob_mean=0.6456`, `risk_mean=64.1`); cleared **`10/10`** genuine (`prob_mean=0.0009`, `risk_mean=1.7`).
- **Live Playwright QA:** Verified Login, all `6` sections, all `4` `System & Models` tabs, Dark/Light themes, `768×900` responsive wrap, `viewer` RBAC (`viewerCanScore=0`, `viewerCanPromote=0`), repeat `Transaction ID` rotation, persistent flash banners, clickable customer card (`CUST-1000` → `CUST-1011`), and PR-AUC-sorted governance dropdowns (`0` `stException`, `0` `<pre><code>`).
- **Live Running Endpoints (current host):** Dashboard `http://localhost:8501/` + SentinelAI FastAPI `http://127.0.0.1:8001` *(port `8000` occupied by another local service PID `3076`).*

### Live UI Screenshots (`docs/screenshots/`)

| Overview (Dark Theme) | Overview (Light Theme) |
| :---: | :---: |
| ![Overview Dark](docs/screenshots/01_overview_dark.png) | ![Overview Light](docs/screenshots/10_overview_light.png) |

| Embedded Live Monitoring | Transaction Analysis (Verdict & Top 3) |
| :---: | :---: |
| ![Live Monitoring](docs/screenshots/02_live_monitoring.png) | ![Transaction Analysis](docs/screenshots/03_fraud_detection_shap.png) |

| Transactions History | Fraud Alerts Investigation Drawer |
| :---: | :---: |
| ![Transactions](docs/screenshots/04_transaction_history.png) | ![Fraud Alerts](docs/screenshots/05_fraud_alerts.png) |

| Customers Profile Cards | Model Performance Tab |
| :---: | :---: |
| ![Customers](docs/screenshots/06_customer_behaviour.png) | ![Model Performance](docs/screenshots/07_model_performance.png) |

| Explainable AI Tab | Monitoring & Drift Tab |
| :---: | :---: |
| ![Explainable AI](docs/screenshots/08_explainable_ai.png) | ![Monitoring](docs/screenshots/09_system_health.png) |

### Honest Current Limitations
1. **Docker Daemon Offline Locally:** `docker compose config --quiet` passed and multi-stage Dockerfiles/CI are implemented, but live `docker compose up --build` has not been executed on this host (`dockerDesktopLinuxEngine` offline).
2. **PostgreSQL & Redis Daemons Offline Locally:** Verified on SQLite (`aiosqlite`) + bounded in-memory Redis fallback (`API Healthy · Local Cache`). Live Postgres 16 pooling and Redis 7 distributed rate limiting must be verified with Docker running.
3. **Synthetic Demo Weights:** `models/sentinel_model_bundle.joblib` was trained on `operational_transactions_demo`, not live institutional banking data.
4. **Evidently vs Pandas `3.x`:** `evidently==0.7.23` fails import under `pandas==3.1.2`, automatically falling back to SciPy KS + PSI (`scipy_psi_ks_fallback`).
5. **Streamlit Framework Dark-Mode Quirks:** `st.dataframe` (Glide Data Grid canvas) and BaseWeb selectbox right-chevron wrappers retain light surfaces in Dark mode because Streamlit's global `[theme]` base cannot swap dynamically per session without breaking Light mode.
6. **Synchronous CPU SHAP Latency (`~299 ms`):** Fine for interactive triage and moderate streams; sub-50ms SLAs require offloading SHAP generation asynchronously or scaling workers.


---

## v2.0 Upgrade Addendum (Phases 1–8 Completed)

> **Scope & Safety Preserved:** `is_synthetic_demo=true`, simulation-only (no live banking connections), mandatory human approval for `simulated_blocked`, Admin approval + strict gates for model promotion/rollback, and single-tenant CPU-only architecture (`7.65 GB RAM` laptop, zero `torch`/`catboost`/`chromadb`/`faiss-cpu`).

### 1. Phase-by-Phase Implemented Upgrades

| Phase | Summary of Upgrades | Key Modules |
| :--- | :--- | :--- |
| **Phase 1: ML Pipeline & Calibration** | Added `HistGradientBoostingClassifier` (7th algorithm), `OneHotEncoder` LR SMOTE CV benchmark (`0.96002` vs `0.94245` ordinal), disjoint chronological `val_select` / `val_cal` split (`2,000 / 2,000`), 3-fold OOF Platt vs Isotonic auto-selection, `IsolationForest(max_samples=min(1024, n))`, compact `LightGBM` shadow challenger, `models/versions/<version>/` archive + SHA-256 `manifest.json` + dataset fingerprint, categorical reference stats, and sklearn `1.10+` `alpha` fix. | `ml/mlops/integrity.py`, `ml/features/pipeline.py`, `ml/training/train_pipeline.py`, `ml/evaluation/evaluator.py` |
| **Phase 2: Advanced Behavioural Intelligence** | Added causal median/IQR/MAD robust amount Z-score, sequential anomalies (`failed_then_success_retry`, `amount_escalation_streak`, `rapid_geo_or_ip_change`, `is_new_merchant_category`) strictly using `t_prior < t_tx`, bounded `LIMIT 500` DB reads + SQL lifetime aggregates, customer `risk_trend` series, and fixed `list_customers()` SQL `total`. | `ml/features/behavioural.py`, `backend/app/services/behavioural_service.py`, `backend/app/api/routes/customers.py` |
| **Phase 3: Graph-Based Fraud Intelligence** | Added lightweight `networkx==3.7` entity graph (customers, devices, IPs, merchants, payment instruments), shared-device/IP indicators, connected components, ego subgraph payload, and advisory RBAC endpoints `/api/v1/graph/overview` & `/api/v1/graph/entity/{customer_id}` (never auto-labels connected accounts fraudulent). | `ml/graph/{builder,features,service}.py`, `backend/app/api/routes/graph.py` |
| **Phase 4: Risk Intelligence & XAI** | Added shadow-model disagreement (`shadow_probability`, `model_disagreement`), heuristic `uncertainty` band, `skip_shap` flag, on-demand `compute_top_interactions`, non-evasive hypothetical counterfactuals (`hypothetical: true`), and SHA-256 verification before `joblib.load()`. | `ml/explainability/counterfactuals.py`, `ml/explainability/shap_explainer.py`, `ml/inference/{scoring,risk_engine}.py`, `backend/app/services/prediction_service.py` |
| **Phase 5: MLOps Integrity & Drift** | Removed silent `versions[0]` fallback, implemented atomic bundle-before-DB swap with `.backup` restore, enforced strict promotion gates (`PR-AUC >= 0.70`, `ROC-AUC >= 0.75`, `Recall >= 0.65`, `FPR <= 0.05`, `Brier <= 0.05`, `ECE <= 0.05`), added categorical PSI+TVD drift & Page-Hinkley concept drift, windowed labeled trends, `/api/v1/models/integrity`, and suppressed `evidently` `SyntaxWarning`. | `ml/mlops/{registry,monitoring}.py`, `ml/evaluation/drift.py`, `backend/app/services/monitoring_service.py`, `backend/app/api/routes/models_mgmt.py` |
| **Phase 6: Investigation Assistant** | Added 3 simulation SOP policy docs, TF-IDF cosine SOP RAG, and deterministic 5-node state graph separating Observed Facts / Matched Policies / Hypotheses / Recommended Next Step (`auto_block_executed=false`) at `POST /api/v1/assistant/investigate/{transaction_id}` (Analyst/Admin RBAC + audited). | `docs/policies/*.md`, `backend/app/services/assistant_service.py`, `backend/app/api/routes/assistant.py` |
| **Phase 7: Dashboard Integration (6 Sections Preserved)** | Integrated counterfactual/disagreement/uncertainty readouts (`Transaction Analysis`), 5th drawer tab `Network & Assistant` with Plotly ego graph + cited briefs (`Fraud Alerts`), customer `risk_trend` timeline (`Customers`), concept drift + SHA-256 integrity + categorical drift (`System & Models -> Monitoring`), and `Avg Fraud Prob (%)` trend trace (`Overview`). | `dashboard/api_client.py`, `dashboard/components/charts.py`, `dashboard/pages/{fraud_detection,fraud_alerts,customer_behaviour,system_health}.py` |
| **Phase 8: Security, Scaling & QA** | Added JWT `iss` + `jti`, strict prod startup guards (`DEMO_MODE`/`SEED_DEMO_USERS`/default passwords blocked), explicit CORS + CSP + HTTPS-conditional HSTS, alert transition state machine, SQL `GROUP BY` aggregations in `/analytics/overview` (`avg_fraud_probability` added), atomic Redis `tx:state`, non-polluting rate-limiter, and cold/warm latency test separation. | `backend/app/core/{security,config}.py`, `backend/app/main.py`, `backend/app/api/routes/{alerts,analytics}.py`, `backend/app/database/redis_client.py` |

### 2. Verified Champion Model (`v20261225.115243` vs Phase 0 `v20261218.091119`)

- **New Champion:** `XGBoost` (`sigmoid` Platt calibration, threshold `0.39963`, shadow challenger `LightGBM`, MLflow Version `3`, SHA-256 `e5c4a327...` **VERIFIED**).
- **Held-Out Test (`4,000` chronological rows):** `PR-AUC 0.98149` | `ROC-AUC 0.99799` | `F1 0.95172` | `Precision 0.95172` | `Recall 0.95172` (`TP=138, FN=7, FP=7, TN=3848`) | `FPR 0.00182` | `Brier 0.00267` (vs `0.00306` Phase 0) | **`ECE 0.00241`** (**-62.6%** vs `0.00645` Phase 0).
- **Latency & Memory (`scripts/run_quality_audit.py`):** Single-tx ML+SHAP `89.59 ms` mean / `106.88 ms` P95 (`11.14 tx/s` vs `3.34 tx/s` Phase 0); standalone warm probe `26.46 ms` full SHAP / `25.23 ms` `skip_shap`; `POST /analyze` `155.04 ms` mean / `179.07 ms` P95 (vs `390.74 ms` / `445.02 ms` Phase 0); RSS `346.39 MB` loaded / `425.01 MB` after bench (`tracemalloc` heap peak `57.79 MB`).
- **Verification:** `ruff check` → `All checks passed!`; `pytest` → `80/80` passing across `18` test modules (`78 passed, 2 failed` before updating the 7-model count & supervised candidate gate filter, then `7/7 passed` on both re-run files).

### 3. Remaining Limitations

- Single-tenant only (no multi-tenant row-level isolation).
- `.git` not initialized in the workspace; `dockerDesktopLinuxEngine` offline locally (live PostgreSQL 16 and Redis 7 remain unverified in this environment; local SQLite + in-memory fallback used).
- `bandit` and `pip-audit` are not installed in `D:\sentinel_venv` — re-run dependency & SAST scans in CI after adding `networkx==3.7`.
- `dashboard/pages/model_performance.py` remains on disk as an unreferenced legacy file superseded by `dashboard/pages/system_models.py`.
- `sentinel_local.db` was not modified to auto-promote `v20261225.115243` (model metadata sync occurs on API startup, and promoting a new active model requires explicit Admin approval when an active model already exists).
- Model weights use `joblib`/pickle; SHA-256 manifests prevent silent tampering, and future migration to `skops` is recommended.
