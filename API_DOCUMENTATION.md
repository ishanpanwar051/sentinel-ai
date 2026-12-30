# SentinelAI REST API Documentation (`API_DOCUMENTATION.md`)

- **Base URL:** `http://localhost:8000/api/v1`
- **Interactive Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`
- **API Version:** `v1` (`1.0.0`)

All API responses attach operational headers:
- `X-Request-ID`: Correlation trace identifier
- `X-Process-Time-Ms`: Server-side request processing time
- `X-RateLimit-Remaining`: Remaining requests in current sliding window (on rate-limited routes)
- `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` (`/api/*`)

---

## 1. Authentication, Roles & Rate Limiting

SentinelAI secures endpoints using **HS256 JWT Bearer tokens** (`Authorization: Bearer <token>`) and three Role-Based Access Control (RBAC) tiers:

| Role | Permissions |
| :--- | :--- |
| **`viewer`** | Read-only access to health, transaction history, alerts, customer profiles, overview analytics, model metrics, SHAP importance, drift & monitoring telemetry |
| **`analyst`** | All `viewer` permissions + real-time/batch transaction scoring, alert triage/simulated blocking (`confirm_human_approval=true`), ground-truth feedback, audit log reads, model approval submission |
| **`admin`** | All `analyst` permissions + model promotion (`approved_active`) and model version rollback |

**Rate Limiting:** Sliding-window quota (`RATE_LIMIT_REQUESTS=120` per `RATE_LIMIT_WINDOW_SECONDS=60` by default) keyed on verified JWT `sub` + client IP (invalid or missing Authorization headers collapse to client IP bucket to prevent header-spoofing bypass). Exceeding quota returns `429 Too Many Requests`.

---

## 2. Endpoint Reference Matrix

| Method | Path | Min Role | Summary |
| :--- | :--- | :---: | :--- |
| `GET` | `/api/v1/health` | Public | Live probe of DB, Redis, ML engine & MLflow store |
| `POST` | `/api/v1/auth/login` | Public | JSON email/password authentication -> JWT |
| `POST` | `/api/v1/auth/token` | Public | OAuth2 form login for Swagger UI Authorize (`hidden` from OpenAPI) |
| `POST` | `/api/v1/auth/register` | Public | Register new account (strictly forced to `viewer` role; password <= 72 bytes) |
| `GET` | `/api/v1/auth/me` | `viewer` | Inspect authenticated user profile and active role |
| `POST` | `/api/v1/transactions/analyze` | `analyst` | Real-time scoring + causal behaviour + SHAP + DB persistence + alerts |
| `POST` | `/api/v1/transactions/batch` | `analyst` | Chronological batch scoring (1–200 transactions, unique IDs enforced) |
| `GET` | `/api/v1/transactions` | `viewer` | Paginated persisted transactions with optional customer/risk/fraud filters |
| `GET` | `/api/v1/transactions/{transaction_id}` | `viewer` | Full forensic transaction record, SHAP breakdown & behavioural report |
| `GET` | `/api/v1/fraud/alerts` | `viewer` | Paginated fraud alerts filtered by `status` and `risk_category` |
| `POST` | `/api/v1/fraud/alerts/{alert_id}/decision` | `analyst` | Human alert review (`simulated_blocked` requires `confirm_human_approval=true`) |
| `GET` | `/api/v1/analytics/overview` | `viewer` | Aggregated DB KPIs, risk distribution, daily trends & payment breakdowns |
| `GET` | `/api/v1/analytics/audit-logs` | `analyst` | Recent security and governance events from `audit_logs` |
| `GET` | `/api/v1/customers` | `viewer` | Profiled customers ordered by transaction count |
| `GET` | `/api/v1/customers/{customer_id}/behavior` | `viewer` | Historical customer baseline (`as_of` cutoff supported; cold-start explicit) |
| `POST` | `/api/v1/customers/{customer_id}/behavior/evaluate` | `viewer` | Non-mutating behavioural check against causal prior history |
| `GET` | `/api/v1/models/performance` | `viewer` | Benchmark metrics, curves, SMOTE CV benchmark, global SHAP & EDA summary |
| `GET` | `/api/v1/models/explainability/global` | `viewer` | Held-out global mean `|SHAP|` feature importances & limitations |
| `GET` | `/api/v1/models/drift` | `viewer` | Live PSI & KS feature drift vs training reference statistics |
| `GET` | `/api/v1/models/monitoring` | `viewer` | Full telemetry: prediction dist, drift, latency, API errors & labeled recall/FPR |
| `POST` | `/api/v1/models/monitoring/feedback` | `analyst` | Record verified delayed fraud/genuine ground-truth label |
| `POST` | `/api/v1/models/monitoring/feedback/batch` | `analyst` | Batch ground-truth label ingestion (1–500 labels) |
| `GET` | `/api/v1/models/mlflow/runs` | `viewer` | Query MLflow experiment runs & run comparisons |
| `GET` | `/api/v1/models/mlflow/registry` | `viewer` | Query `SentinelAI_Fraud_Detector` registry versions & aliases |
| `POST` | `/api/v1/models/{model_id}/submit-approval` | `analyst` | Queue an evaluated candidate model into `pending_approval` |
| `POST` | `/api/v1/models/{model_id}/promote` | `admin` | Promote validated model (`confirm_validation_passed=true` + metric gates) |
| `POST` | `/api/v1/models/{model_id}/rollback` | `admin` | Roll back active model to prior validated version (`confirm_rollback=true` + reason) |

---

## 3. Core Request & Response Contracts

### 3.1 Real-Time Transaction Scoring (`POST /api/v1/transactions/analyze`)

**Request Body:**
```json
{
  "transaction_id": "TXN-2026-0001",
  "customer_id": "CUST-1000",
  "amount": 4250.00,
  "timestamp": "2026-12-18T03:15:00Z",
  "merchant_id": "MRC-CRP-01",
  "payment_method": "crypto_gateway",
  "device_info": "Headless Chromium / Automated",
  "location": "Lagos, NG",
  "ip_address": "198.19.40.88",
  "failed_attempts_last_24h": 4,
  "previous_transactions": [],
  "tx_status": "completed",
  "is_synthetic_demo": true
}
```
Validation rules: `transaction_id` & `customer_id` match `^[A-Za-z0-9_\-]+$`; `amount` in `(0, 10_000_000]`; `payment_method` in `{credit_card, debit_card, digital_wallet, wire_transfer, crypto_gateway}`; `ip_address` valid IPv4/IPv6 shape; `failed_attempts_last_24h` in `[0, 100]`.

**Response Body (`200 OK`, Key Fields):**
```json
{
  "transaction_id": "TXN-2026-0001",
  "customer_id": "CUST-1000",
  "fraud_probability": 0.97523,
  "is_probability_calibrated": true,
  "calibration_method": "sigmoid_platt",
  "anomaly_score": 0.9412,
  "risk_score": 96,
  "risk_category": "High Risk",
  "risk_score_is_calibrated_probability": false,
  "risk_score_note": "Composite operational risk index (0-100) blending calibrated fraud probability and unsupervised anomaly signal; NOT a calibrated probability.",
  "prediction_result": "Fraud",
  "is_fraud_predicted": true,
  "decision_threshold": 0.3775,
  "prediction_confidence": 0.9314,
  "confidence_band": "High Confidence",
  "recommended_action": "RECOMMEND_SIMULATED_BLOCK",
  "model_name": "Random Forest",
  "model_version": "v20261218.091119",
  "risk_factors": ["..."],
  "explanation_summary": "Model risk score driven upward by: ...",
  "shap_explanation": {
    "base_value": 0.49,
    "attribution_space": "base_estimator_probability",
    "positive_contributions": [],
    "negative_contributions": [],
    "all_contributions": []
  },
  "behavioural_analysis": {
    "behavioural_analysis_available": true,
    "history_status": "SUFFICIENT_HISTORY",
    "behavioural_risk_score": 82,
    "detected_deviations": []
  },
  "alert_created": true,
  "alert_id": 43,
  "analyzed_at": "2026-12-18T17:22:24.661217Z"
}
```

### 3.2 Batch Scoring (`POST /api/v1/transactions/batch`)
- Accepts `{"transactions": [...]}` (`1 <= len <= 200`).
- Rejects intra-batch duplicate `transaction_id` entries upfront with `422 Unprocessable Entity` before writing to DB.
- Sorts batch entries chronologically by `timestamp` so earlier transactions update causal customer state prior to later transactions in the same batch.

### 3.3 Human-Gated Alert Decision (`POST /api/v1/fraud/alerts/{alert_id}/decision`)
```json
{
  "decision": "simulated_blocked",
  "confirm_human_approval": true,
  "notes": "Verified unauthorized Lagos IP + headless browser session with cardholder."
}
```
- Submitting `"decision": "simulated_blocked"` with `"confirm_human_approval": false` returns `400 Bad Request`.
- Updates alert status (`simulated_blocked` marks transaction status `simulated_blocked` in DB only; zero live payment processor calls).

### 3.4 Human-Gated Model Governance
- `POST /api/v1/models/{model_id}/submit-approval`: Verifies candidate satisfies test gate (`PR-AUC >= 0.40`, `ROC-AUC >= 0.55`, supervised `Recall >= 0.40`).
- `POST /api/v1/models/{model_id}/promote` & `POST /api/v1/models/{model_id}/rollback`: Requires `admin` role + `confirm_validation_passed=true` / `confirm_rollback=true`, updates PostgreSQL & MLflow aliases (`champion` / `previous_stable` / `rolled_back`), swaps versioned bundle if archived, invalidates `models:performance` Redis cache, and logs to `audit_logs`.

---

## 4. Standardized Error Format

All errors return a consistent JSON structure:
```json
{
  "error": "validation_error",
  "message": "Input payload failed schema validation (amount: Input should be greater than 0)",
  "details": [],
  "path": "/api/v1/transactions/analyze"
}
```
- `400 Bad Request`: Safety gate violation (e.g., missing `confirm_human_approval`, missing `confirm_validation_passed`, or missing `confirm_rollback`).
- `401 Unauthorized`: Missing, malformed, tampered, or expired JWT.
- `403 Forbidden`: Insufficient RBAC role or deactivated account.
- `404 Not Found`: Missing transaction, alert, or model ID.
- `409 Conflict`: Duplicate email on register or duplicate `transaction_id` on `/analyze`.
- `422 Unprocessable Entity`: Pydantic schema error (includes concise field summary in `message`).
- `429 Too Many Requests`: Sliding-window rate limit exceeded.
- `503 Service Unavailable`: ML bundle unavailable on disk or underlying database operation failure (`SQLAlchemyError`, sanitized without leaking raw tracebacks).
