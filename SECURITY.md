# SentinelAI Security Architecture & Audit Policy (`SECURITY.md`)

## 1. Security Controls Implemented

| Control Area | Implementation | Verified Location |
| :--- | :--- | :--- |
| **Authentication (JWT)** | HS256 signed JWTs containing `exp`, `sub`, `iat`, `iss` (`sentinel-ai`), and unique `jti`; strict `issuer` validation and explicit rejection of `JWT_ALGORITHM=none`. | [`backend/app/core/security.py`](backend/app/core/security.py) |
| **Password Hashing** | Salted `bcrypt` digests (`rounds=12`). Enforces `<= 72` UTF-8 byte cap at Pydantic schema (`422`) and `hash_password` / `verify_password` boundaries. | [`backend/app/core/security.py`](backend/app/core/security.py), [`backend/app/schemas/contracts.py`](backend/app/schemas/contracts.py) |
| **RBAC & Least Privilege** | Three enforced roles (`viewer`, `analyst`, `admin`). Public `POST /api/v1/auth/register` hardcodes `role="viewer"`. Investigation assistant (`/api/v1/assistant/investigate/*`) and alert decisions require `analyst`/`admin`; model promotion/rollback and finalized alert overrides require `admin`. | [`backend/app/api/deps.py`](backend/app/api/deps.py), [`backend/app/api/routes/auth.py`](backend/app/api/routes/auth.py), [`backend/app/api/routes/assistant.py`](backend/app/api/routes/assistant.py) |
| **Alert Transition State Machine** | Validates allowed state transitions (`open`, `escalated`, `approved_genuine`, `dismissed`, `simulated_blocked`); returns `409 Conflict` when non-admins attempt to override finalized dispositions. | [`backend/app/api/routes/alerts.py`](backend/app/api/routes/alerts.py) |
| **Model Artifact Integrity** | SHA-256 verification via `models/manifest.json` before `joblib.load()` deserialization; versioned bundle promotion/rollback executes atomic bundle-before-DB swap with `.backup` restore on DB commit failure and rejects missing/tampered manifests (`409 Conflict`). | [`ml/mlops/integrity.py`](ml/mlops/integrity.py), [`ml/mlops/registry.py`](ml/mlops/registry.py), [`backend/app/api/routes/models_mgmt.py`](backend/app/api/routes/models_mgmt.py) |
| **Strict Model Promotion Gates** | Rejects candidates failing `min_pr_auc=0.70`, `min_roc_auc=0.75`, `min_recall=0.65`, `max_fpr=0.05`, `max_brier=0.05`, `max_ece=0.05`, or regressing `>0.02` PR-AUC below champion; `submit-approval` enforces the full metric gate dict. | [`ml/mlops/registry.py`](ml/mlops/registry.py), [`backend/app/api/routes/models_mgmt.py`](backend/app/api/routes/models_mgmt.py) |
| **SQL Injection Protection** | Parameterized SQLAlchemy 2.0 ORM queries (including SQL `SUM`/`CASE`/`AVG`/`COUNT`/`GROUP BY` analytics aggregations) and strict regex ID validation. Zero raw interpolated SQL. | [`backend/app/database/repositories.py`](backend/app/database/repositories.py), [`backend/app/api/routes/analytics.py`](backend/app/api/routes/analytics.py) |
| **Rate Limiting & Atomic State** | Sliding-window limiter validates Bearer JWT before keying by `sub` (unauthenticated/forged tokens collapse to IP buckets) and no longer pollutes the sliding window on rejected hits. Redis `tx:state` uses atomic `rpush`/`ltrim` + `asyncio.Lock` fallback. | [`backend/app/core/rate_limit.py`](backend/app/core/rate_limit.py), [`backend/app/database/redis_client.py`](backend/app/database/redis_client.py) |
| **Production Startup Guards** | `validate_production_security()` aborts startup when `ENVIRONMENT=production` with weak/default `SECRET_KEY`, `JWT_ALGORITHM=none`, `DEMO_MODE=true`, `SEED_DEMO_USERS=true`, or default demo passwords. | [`backend/app/core/config.py`](backend/app/core/config.py) |
| **CORS & HTTP Defensive Headers** | Explicit CORS allow-listed methods and headers (`Authorization`, `Content-Type`, `X-Request-ID`, `Accept`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Content-Security-Policy: default-src 'self'; frame-ancestors 'none'`, HTTPS-conditional `Strict-Transport-Security`, and `Cache-Control: no-store` on `/api/*`. | [`backend/app/main.py`](backend/app/main.py) |
| **UI XSS Mitigation** | Interpolated values rendered inside Streamlit HTML cards/badges pass through `html.escape()`. | [`dashboard/styles.py`](dashboard/styles.py), [`dashboard/components/ui.py`](dashboard/components/ui.py) |
| **Human-in-the-Loop & AI Safety** | `simulated_blocked` requires `confirm_human_approval=true`; Investigation Assistant strictly separates Observed Facts / Matched SOPs / Hypotheses / Next Step with `auto_block_executed=false`; counterfactuals marked `hypothetical: true` and non-evasive; connected graph accounts are never auto-labeled fraudulent. | [`backend/app/services/assistant_service.py`](backend/app/services/assistant_service.py), [`ml/explainability/counterfactuals.py`](ml/explainability/counterfactuals.py), [`ml/graph/service.py`](ml/graph/service.py) |
| **Immutable Audit Trail** | Logins, registrations, scorings, alert decisions, ground-truth labels, assistant briefs, model submissions, promotions, and rollbacks log structured records to `audit_logs`. | [`backend/app/services/audit_service.py`](backend/app/services/audit_service.py) |

---

## 2. Security Verification Summary

- **Lint & Static Check:** `ruff check backend ml dashboard scripts tests --no-cache` -> `All checks passed!` (`exit 0`).
- **Automated Test Suite:** `80/80` tests passing across `18` test files (initial full run `78 passed, 2 failed`, followed by fixing the two outdated expectations for 7 models & strict promotion gates and verifying `7/7 passed` in `test_api_integration.py` and `test_phase12_mlops.py`). Covers SQLi payloads, JWT `alg=none`/signature/issuer/expiry checks, bcrypt 72-byte limit, forged-header rate-limit protection, alert transition RBAC, production startup guards, SHA-256 tamper rejection, RBAC on graph/assistant endpoints, and Streamlit AppTest XSS/empty/error states.
- **Bundle Integrity Check:** `models/manifest.json` verified against `models/sentinel_model_bundle.joblib` (`VERIFIED`, SHA-256 `e5c4a327029f41974ccbb92c62261e98b379bdd4f4e279e93951747917a80d4b`).
- **Dependency Scanning Note:** Phase 14 `pip-audit` previously scanned `166` frozen packages with `0` known vulnerabilities. `networkx==3.7` was added in Phase 3; `pip-audit` / `bandit` binaries were not installed in `D:\sentinel_venv` during Phase 8 verification, so re-running `pip-audit` in CI is recommended before deployment.
- **Known Architectural Boundary:** Single-tenant deployment only (multi-tenant row-level isolation is deferred). `joblib`/pickle serialization still carries inherent Python deserialization risk — SHA-256 manifests mitigate tampering, not compromised training pipelines; migrating serialized models to `skops` is a future enhancement.

---

## 3. Production Pre-Flight Security Checklist

Do **NOT** expose SentinelAI to untrusted networks with default `.env.example` settings:
1. Generate a 64-char random `SECRET_KEY`: `python -c "import secrets; print(secrets.token_hex(32))"`.
2. Set `ENVIRONMENT=production`, `DEMO_MODE=false`, `SEED_DEMO_USERS=false`, and replace all default operator passwords.
3. Rotate `POSTGRES_PASSWORD`, restrict `CORS_ORIGINS`, terminate TLS at a reverse proxy (activates HSTS), and enable live `Redis` (`REDIS_URL`) for shared multi-worker rate limiting.
4. Re-run `pip-audit` and `bandit` in CI, and migrate local SQLite fallback to PostgreSQL 16 + Alembic.

---

## 4. Reporting Vulnerabilities

Avoid opening public GitHub issues with exploit details. Report privately to the repository maintainer with reproduction steps, affected paths, and impact assessment.
