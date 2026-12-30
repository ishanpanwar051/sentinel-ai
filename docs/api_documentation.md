# SentinelAI REST API Documentation

Base URL: `http://localhost:8000/api/v1`  
Interactive Swagger Docs: `http://localhost:8000/docs`  
ReDoc: `http://localhost:8000/redoc`

## Authentication & RBAC

SentinelAI uses HS256 JWT Bearer authentication with bcrypt password hashing and three RBAC roles:
- `admin`: Full access (transaction scoring, alert approval/simulated blocking, audit logs, model promotion).
- `analyst`: Real-time transaction scoring, batch scoring, alert review/simulated blocking, customer profiles, analytics.
- `viewer`: Read-only access to dashboards, transaction history, alerts, and model metrics.

### `POST /api/v1/auth/login`
Authenticate and receive a JWT access token.

```json
{
  "email": "analyst@sentinelai.dev",
  "password": "SentinelAnalyst!2026"
}
```

### `POST /api/v1/auth/register`
Self-registers a new account (strictly assigned `viewer` role to prevent privilege escalation).

### `GET /api/v1/auth/me`
Returns authenticated user identity and role.

---

## Core Endpoints

### `POST /api/v1/transactions/analyze`
Scores a single transaction using causal customer behavioural profiling, calibrated supervised ML, Isolation Forest anomaly detection, and local SHAP attribution.

Required Role: `admin` or `analyst`

Request Body:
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
  "is_synthetic_demo": true
}
```

Response Highlights:
- `transaction_id`: Unique transaction identifier
- `prediction_result`: `"Fraud"`, `"Suspicious"`, or `"Genuine"`
- `fraud_probability`: Calibrated fraud probability (`[0, 1]`, `is_probability_calibrated=true`)
- `risk_score`: Composite risk score (`0–100`, with `risk_score_is_calibrated_probability=false`)
- `risk_category`: `Low Risk` (`0–29`), `Medium Risk` (`30–69`), `High Risk` (`70–100`)
- `prediction_confidence`: Uncertainty-aware confidence (`confidence_band`)
- `shap_explanation`: Positive & negative SHAP feature contributions and grounded text summary
- `behavioural_analysis`: Comparison vs historical customer baseline (`behavioural_analysis_available=false` when no prior history exists)
- `analyzed_at`: UTC timestamp when ML/XAI scoring completed

Response Headers:
- `X-Request-ID`: Correlation trace ID
- `X-Process-Time-Ms`: Server-side request latency in milliseconds
- `X-RateLimit-Remaining`: Remaining sliding-window request quota

### `POST /api/v1/transactions/batch`
Scores up to 200 transactions chronologically so earlier transactions update causal customer profiles before later ones.

### `GET /api/v1/transactions`
Paginated transaction history with filters (`customer_id`, `risk_category`, `is_fraud_predicted`, `limit`, `offset`).

### `GET /api/v1/transactions/{id}`
Detailed forensic record including full SHAP attributions and behavioural comparison.

### `GET /api/v1/fraud/alerts`
Lists Medium/High risk alerts (`status`, `risk_category`, `requires_human_approval=true`).

### `POST /api/v1/fraud/alerts/{alert_id}/decision`
Human-in-the-loop review (`approved_genuine`, `simulated_blocked`, `escalated`, `dismissed`). Setting `simulated_blocked` requires `confirm_human_approval: true` and only simulates blocking while writing an immutable `audit_logs` entry.

### `GET /api/v1/analytics/overview`
Real-time KPIs computed from PostgreSQL (cached in Redis): total/fraud/genuine counts, fraud amount, detection rate, average risk score, trends, and risk distribution.

### `GET /api/v1/customers/{customer_id}/behavior`
Returns customer behavioural profile or explicitly marks `behavioural_analysis_available: false` when no history exists.

### `GET /api/v1/models/performance`
Returns evaluated comparison across all 6 ML algorithms (Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, Confusion Matrix, Brier/ECE, PR/ROC curves), SMOTE CV benchmark, global SHAP importance, and EDA summary.

### `GET /api/v1/models/drift`
Computes live PSI and Kolmogorov-Smirnov data drift metrics comparing recent analyzed transactions against the training reference distribution.

### `POST /api/v1/models/{model_id}/promote`
Admin-only human-gated promotion requiring `confirm_validation_passed: true` and PR-AUC validation threshold check.

### `GET /api/v1/health`
Real live status for PostgreSQL/DB, Redis, ML inference engine, and MLflow tracking store.
