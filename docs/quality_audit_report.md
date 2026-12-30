# SentinelAI Complete Application Quality, Security & Performance Audit Report (Phase 14)

**Audit Date:** 2026-12-18  
**Environment Audited:** Python 3.12.13 (CPU-only, Windows 64-bit), SQLite (`aiosqlite`) / PostgreSQL ORM + Alembic (`d81c2f4a9e12`), Redis in-memory fallback (`redis` unreachable locally), FastAPI + Streamlit + MLflow + Docker Compose.

---

## 1. Comprehensive Automated Test Report

Every test was executed cleanly via `pytest -v --tb=short` with zero skipped tests, zero mocked-out failures, and zero lint errors (`ruff check backend ml dashboard scripts tests`: `All checks passed!`; `docker compose config --quiet`: exit code `0`).

| Test Module | Audit Scope | Cases | Passed | Failed | Skipped |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `tests/test_ml_pipeline.py` | Core validation, cleaning, anti-leakage, cold start, risk bands, metrics, drift, public adapters & E2E engine + SHAP | 10 | 10 | 0 | 0 |
| `tests/test_phase2_eda.py` | Dataset loaders (`creditcard`, `ieee_cis`), schema validation, downcast, EDA charts & reports | 6 | 6 | 0 | 0 |
| `tests/test_phase3_preprocessing.py` | Feature engineering, train-only outliers & selection, SMOTE strictly inside CV folds, serialization | 7 | 7 | 0 | 0 |
| `tests/test_phase4_training.py` | Temporal expanding validation & 6-model training/HPO/MLflow pipeline | 2 | 2 | 0 | 0 |
| `tests/test_phase5_evaluation.py` | Imbalance-aware model selection, threshold sweeps & error analysis | 3 | 3 | 0 | 0 |
| `tests/test_phase6_explainability.py` | SHAP global/local attributions, visualizations & CLI reports | 3 | 3 | 0 | 0 |
| `tests/test_phase7_engine.py` | Composite RiskScorer, FraudDecisionEngine human-gated blocking, validation & PredictionService | 4 | 4 | 0 | 0 |
| `tests/test_phase8_api.py` | OpenAPI Swagger, response contract, DI override, 503 missing model, 429 quota, 404/401 handling | 5 | 5 | 0 | 0 |
| `tests/test_phase9_persistence.py` | All 8 DB tables, repository CRUD/pagination, Redis TTL/state/invalidation, 503 DB failure handler | 3 | 3 | 0 | 0 |
| `tests/test_phase10_behavioural.py` | All 10 metrics, rolling windows (`10m`/`1h`/`24h`/`7d`/`30d`), 6 risk indicators, zero leakage, API `/behavior/evaluate` | 6 | 6 | 0 | 0 |
| `tests/test_phase11_ui.py` | Dark/Light themes, 21 Plotly charts, API client error handling, Streamlit `AppTest` across all 9 pages + empty/error states | 4 | 4 | 0 | 0 |
| `tests/test_phase12_mlops.py` | MLflow run comparison & bundle rollback, prediction dist, PSI/KS + Evidently probe, labeled recall/FPR & rollback workflow | 3 | 3 | 0 | 0 |
| `tests/test_phase13_deployment.py` | Docker Compose 5-service topology & CLI validation, multi-stage Dockerfiles, LF entrypoint, CI YAML, HTTP MLflow health | 4 | 4 | 0 | 0 |
| `tests/test_phase14_security_and_performance.py` | SQLi payloads, JWT `alg=none`/tampering/expiry, bcrypt 72B check, rate-limit hardening, security headers, RBAC, concurrency | 7 | 7 | 0 | 0 |
| `tests/test_api_integration.py` | Auth role-escalation prevention, RBAC, input validation, E2E scoring -> alert -> simulated human block | 4 | 4 | 0 | 0 |
| **Total** | **All 10 Quality Domains Covered** | **71** | **71** | **0** | **0** |

> **Scope Conditions:** API & persistence tests execute against isolated temporary `sqlite+aiosqlite` databases (`tests/conftest.py`) and `RedisService`'s in-memory fallback because local PostgreSQL and Redis containers were not active on the host. Streamlit UI `AppTest` suite mocks HTTP calls at `SentinelAPIClient._request`.

---

## 2. Security Audit & Critical/High Issues Resolved

### Automated Dependency & Static Code Scans
- **Dependency CVE Audit (`pip-audit` against `166` frozen packages from venv):** `No known vulnerabilities found` (`AUDIT_EXIT=0`).
- **AST Static Code Security Scan (`backend/`, `ml/`, `dashboard/`, `scripts/`):**
  - `0` instances of `eval()`, `exec()`, `os.system()`, `pickle.load(s)`, `yaml.unsafe_load()`, `subprocess(..., shell=True)`, or string-interpolated raw SQL (`SELECT ... f"..."`).
  - `8` UI `unsafe_allow_html=True` sites inspected; remaining dynamic values hardened with `html.escape()`.

### Audit Findings & Bug Fixes Implemented

| ID | Severity | Component | Finding Identified | Fix Verified |
| :---: | :---: | :--- | :--- | :--- |
| **SEC-01** | **High** | `backend/app/core/rate_limit.py`, `backend/app/api/routes/auth.py` | Rate-limit key hashed unverified `Authorization` headers (allowing attackers to bypass IP brute-force limits with randomized dummy headers) and omitted `/api/v1/auth/token`. | Verified Bearer JWT via `decode_access_token` before keying on user identity; unverified/forged headers fall back to IP bucket. Added `enforce_rate_limit` to `/auth/token`. Verified in `test_rate_limit_cannot_be_bypassed_by_forged_headers_and_covers_token`. |
| **SEC-02** | **High** | `backend/app/core/security.py`, `backend/app/schemas/contracts.py` | `bcrypt==5.1.0` raises `ValueError` on inputs `> 72` UTF-8 bytes while `UserRegisterRequest` allowed up to `128` chars, causing unhandled HTTP `500` during registration. | Enforced `<= 72` UTF-8 byte cap cleanly in Pydantic (`422 validation_error`) and `hash_password()` / `verify_password()`. Verified in `test_bcrypt_password_hashing_and_72_byte_boundary`. |
| **PERF-01** | **High** | `backend/app/database/redis_client.py` | `GET /api/v1/health` blocked for `~1.53s` per request (`mean: 1587.6 ms`, `p50: 1536.46 ms`) retrying unreachable localhost Redis TCP socket on every probe. | Reduced connect timeout to `0.35s` and added a `10s` failure reconnect cooldown in `ping()`. `GET /api/v1/health` median dropped to **`16.95 ms`** (`~90x` improvement on warm checks). |
| **SEC-03** | **Med-High** | `backend/app/core/config.py`, `backend/app/core/security.py` | `validate_production_security()` did not validate minimum cryptographic key length (`>= 32`) or reject `JWT_ALGORITHM=none`, and `decode_access_token` lacked explicit `require` options. | Enforced `>= 32`-char `SECRET_KEY` and rejected `alg=none` in production config & token functions; required `["exp", "sub", "iat"]` claims on decode. Verified in `test_jwt_security_alg_none_tampering_expiry_and_secret_policy`. |
| **CONC-01** | **Medium** | `backend/app/database/redis_client.py`, `backend/app/services/prediction_service.py` | Redis ZSET rate-limit used `{f"{now}": now}` causing same-microsecond concurrent key overwrites; ML+SHAP inference ran directly on FastAPI's async event loop. | Added per-request `uuid` suffix to Redis ZSET members and offloaded CPU-bound `engine.predict_transaction` via `asyncio.to_thread(...)`. |
| **SEC-04** | **Medium** | `backend/app/main.py` | HTTP responses lacked baseline security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, proxy `Cache-Control`). | Added defensive headers inside `request_context_middleware` (`Cache-Control: no-store` for `/api/`). Verified in `test_security_headers_and_duplicate_batch_transaction_id_rejected`. |
| **VAL-01** | **Medium** | `backend/app/schemas/contracts.py` | `TransactionBatchRequest` accepted duplicate `transaction_id` items in one batch, causing partial DB commits before mid-batch `409` failure. | Added batch uniqueness validator rejecting duplicate `transaction_id` entries upfront (`422`). |
| **SEC-05** | **Low** | `dashboard/app.py`, `dashboard/pages/fraud_alerts.py`, `dashboard/pages/fraud_detection.py` | Remaining interpolated fields inside `unsafe_allow_html=True` blocks lacked explicit `html.escape()`. | Escaped interpolated UI strings cleanly via `html.escape()`. |

### Security Controls Verified
- **SQL Injection Protection:** Parameterized SQLAlchemy ORM queries + Pydantic regex ID validation (`^[A-Za-z0-9_\-]+$`); SQLi probes verified blocked/harmless.
- **JWT & Authentication:** Signed HS256 JWTs with `exp`, `sub`, `iat`, `iss`; unsigned `alg=none`, forged signatures, and expired tokens return `401`.
- **Password Hashing:** Salted `bcrypt` digests (`rounds=12`, `$2b$`), strict 72-byte ceiling enforced.
- **RBAC & Human-in-the-Loop Safety:** Registration hardcodes `viewer` role against escalation; `viewer` blocked (`403`) from scoring/feedback/audit/model management; `analyst` blocked (`403`) from model promotion/rollback; blocking stays simulation-only requiring explicit `confirm_human_approval=true`.
- **Audit Logging:** Authentication, transaction analysis, alert review, ground-truth feedback, model approval, and rollback actions persist to immutable `audit_logs`.

---

## 3. Empirical Performance Benchmark Report

Measured locally via [`scripts/run_quality_audit.py`](../scripts/run_quality_audit.py) (`reports/quality_audit_metrics.json`) on CPU-only Python 3.12 against an isolated temporary SQLite async DB and in-memory Redis fallback:

### Model Inference & Memory Footprint
| Metric | Observed Measurement |
| :--- | :---: |
| Inference Bundle Load (`Random Forest` + Platt Calibrator + `Isolation Forest` + `TreeExplainer`) | **`869.47 ms`** |
| Single-Transaction Scoring + SHAP Latency (`n=25`, sequential) | Mean **`298.73 ms`** \| P50 **`297.64 ms`** \| P95 **`341.72 ms`** \| Max **`363.79 ms`** |
| Single-Process Scoring Throughput | **`3.34 tx/s`** |
| Process RSS Working Set (Before Bundle Load -> After Load -> Post-Benchmarks) | **`219.29 MiB`** -> **`250.74 MiB`** (`+31.45 MiB`) -> **`332.22 MiB`** |
| Python Traced Heap Peak (`tracemalloc`) | **`56.85 MiB`** |

### API Response Latency, Concurrency & Database Queries
| Operation | N / Burst | Mean (ms) | P50 (ms) | P95 (ms) | Max (ms) | Throughput / Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GET /api/v1/health` *(after 10s Redis cooldown fix)* | 20 | `91.68` | **`16.95`** | `100.93` | `1498.20` *(1st probe)* | 100% (`200`) |
| `GET /api/v1/transactions?limit=50` | 20 | `73.21` | `70.68` | `91.25` | `126.28` | 100% (`200`) |
| `POST /api/v1/transactions/analyze` | 20 | `390.74` | `387.47` | `445.02` | `481.16` | 100% (`200`) |
| Concurrent Reads (`asyncio.gather`) | 25 | — | — | — | `2014.28` wall | **`12.41 req/s`** (`25/25`) |
| Concurrent Scoring (`asyncio.gather`) | 12 | — | — | — | `4806.33` wall | **`2.50 req/s`** (`12/12`) |
| DB `TransactionRepository.list_prior_for_customer` | 20 | `7.89` | `7.44` | `12.48` | `16.97` | Indexed `(customer_code, timestamp)` |
| DB `TransactionRepository.get_by_transaction_id` | 20 | `23.62` | `21.15` | `32.46` | `52.41` | Indexed unique key |
| DB `TransactionRepository.list_paginated(25)` | 20 | `64.57` | `65.61` | `82.58` | `83.27` | Joined `fraud_predictions` |

---

## 4. Remaining Honest Limitations

1. **Docker Daemon Offline Locally:** `docker compose config --quiet` succeeded (`exit 0`) and multi-stage Dockerfiles + CI validation (`docker-validation`) are implemented, **however** live `docker compose up --build` container execution could not run on this workstation because Docker Desktop's engine (`dockerDesktopLinuxEngine`) was stopped.
2. **Database & Cache Test Targets:** Automated integration tests and performance benchmarks executed against temporary `sqlite+aiosqlite` databases and `RedisService`'s in-memory fallback; throughput and connection pooling under live `postgres:16-alpine` and `redis:7-alpine` containers should be verified once Docker Desktop is started.
3. **Evidently AI vs Pandas 3.x:** `evidently==0.7.23` fails import under `pandas==3.1.2` (`ImportError` on removed `pandas.core.dtypes.common.infer_dtype_from_object`); SentinelAI transparently falls back to exact SciPy KS-test and PSI monitoring (`evidently.engine="scipy_psi_ks_fallback"`).
4. **CPU Inference Latency Budget:** Real-time synchronous `Random Forest` + `TreeExplainer` SHAP attribution averages `~299 ms` on CPU. High-throughput deployments requiring `<50 ms` p95 scoring should run multiple workers behind a load balancer or defer synchronous per-transaction SHAP computation to asynchronous alert/detail inspection.
5. **Synthetic Demo Baseline:** The operational bundle (`models/sentinel_model_bundle.joblib`) is trained on synthetic transactions (`synthetic_demo`) and must be retrained on real historical fraud logs before production decisioning.
6. **Development Security Defaults:** Local `.env.example` / development mode ships with `SEED_DEMO_USERS=true` and a development `SECRET_KEY` (explicitly blocked if `ENVIRONMENT=production` without replacement).
