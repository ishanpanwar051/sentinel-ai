# SentinelAI Deployment & Operations Guide

## 1. Architecture Overview (5-Service Container Stack)

`docker-compose.yml` orchestrates the complete SentinelAI platform across an isolated bridge network (`sentinel_net`) tuned for CPU-only execution on an **8 GB RAM** workstation (~3.3 GB combined memory limits):

| Service | Container | Port | Storage Volume | Health Check | Memory Cap |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **PostgreSQL 16** | `sentinel-postgres` | `5432` | `sentinel_pg_data` | `pg_isready` | `512 MB` |
| **Redis 7** | `sentinel-redis` | `6379` | `sentinel_redis_data` | `redis-cli ping` | `256 MB` |
| **MLflow Server** | `sentinel-mlflow` | `5000` | `sentinel_mlflow_data` | `curl /health` | `512 MB` |
| **FastAPI Backend** | `sentinel-backend` | `8000` | `sentinel_models_data` | `curl /api/v1/health` | `1536 MB` |
| **Streamlit Dashboard** | `sentinel-dashboard` | `8501` | Stateless client | `curl /_stcore/health` | `512 MB` |

### Key Production Design Features
- **Multi-Stage Docker Builds:** `docker/backend.Dockerfile`, `docker/dashboard.Dockerfile`, and `docker/mlflow.Dockerfile` build Python virtual environments cleanly in a builder stage and copy only runtime dependencies into minimal non-root (`sentinel`, UID `10001`) `python:3.12-slim` runtime images.
- **Automated Database Initialization:** `docker/backend-entrypoint.sh` executes `alembic -c backend/alembic.ini upgrade head` against PostgreSQL before launching Uvicorn, ensuring all 8 schema tables, composite indexes, and delayed ground-truth label columns exist.
- **Automated Bootstrap Fallback:** If `models/sentinel_model_bundle.joblib` is absent on first container boot, `backend-entrypoint.sh` trains a lightweight synthetic baseline (`--n-synthetic 4000`) automatically so the backend becomes healthy without manual intervention.
- **Log Rotation:** All containers use `json-file` logging capped at `10m` per file with `max-file: "3"` to prevent unbounded disk growth.

---

## 2. Quick Start (Local Docker Compose)

### Prerequisites
- Docker Engine `>= 24.x` (or Docker Desktop running) and Docker Compose `v2.x+`.
- At least 4 GB available RAM and 6 GB free disk space.

### Launch the Stack

```bash
# 1. (Optional) Copy and customize environment variables
cp .env.example .env

# 2. Build all multi-stage images and start all 5 services
docker compose up --build
```

Wait until `sentinel-backend` and `sentinel-dashboard` report `healthy` status (`docker compose ps`).

### Service Endpoints
- **Streamlit Dashboard:** `http://localhost:8501`
- **FastAPI Swagger UI:** `http://localhost:8000/docs`
- **System Health JSON:** `http://localhost:8000/api/v1/health`
- **MLflow Tracking & Registry UI:** `http://localhost:5000`

### Optional: Seed Simulated Transactions in Docker

Once `backend` is healthy, you can run the demo seed script inside the running backend container (or via local Python):

```bash
docker compose exec backend python -m scripts.seed_demo_data
```

---

## 3. Lifecycle Commands (Stopping, Restarting & Updating)

```bash
# Run detached in background
docker compose up --build -d

# Check container status and health checks
docker compose ps

# Follow real-time logs across all or specific services
docker compose logs -f --tail=100
docker compose logs -f backend mlflow

# Stop containers cleanly while keeping PostgreSQL, Redis, MLflow & model volumes intact
docker compose stop

# Start previously stopped containers
docker compose start

# Restart a single service (e.g. after .env or model update)
docker compose restart backend

# Tear down containers and network (preserves named volumes!)
docker compose down

# FULL RESET: remove containers AND wipe all persistent volumes (database, redis, mlflow, models)
docker compose down -v
```

---

## 4. Environment Configuration & Production Security Hardening

`.env.example` documents every environment variable. Before exposing SentinelAI beyond `localhost`:

1. Set `ENVIRONMENT=production` and generate a cryptographically random `SECRET_KEY`:
   ```bash
   python -c "import secrets; print(secrets.token_hex(32))"
   ```
   *(The API refuses startup in `ENVIRONMENT=production` if the default development `SECRET_KEY` is still present.)*
2. Replace `POSTGRES_USER`, `POSTGRES_PASSWORD`, and default demo account passwords.
3. Set `SEED_DEMO_USERS=false` and `DEMO_MODE=false` for non-demo deployments.
4. Restrict `CORS_ORIGINS` and `MLFLOW_ALLOWED_HOSTS` strictly to deployed hostnames/domains.

---

## 5. CI/CD Pipeline (`.github/workflows/ci.yml`)

Every push or pull request to `main` / `master` executes two jobs:
1. **`lint-and-test`:**
   - Installs dependencies, verifies LF line endings on `docker/backend-entrypoint.sh`, runs `ruff check backend ml dashboard scripts tests`, validates lightweight ML pipeline training, tests `alembic upgrade head` cleanly, and runs the full `pytest -v --tb=short` suite.
2. **`docker-validation`:**
   - Validates `docker compose config --quiet`, builds all three multi-stage Dockerfiles (`backend.Dockerfile`, `dashboard.Dockerfile`, `mlflow.Dockerfile`) with Buildx caching, and executes container import smoke tests.

---

## 6. Troubleshooting

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `docker compose` fails with `cannot find //./pipe/dockerDesktopLinuxEngine` | Docker Desktop / Docker Engine daemon is stopped. | Start Docker Desktop and wait for the engine icon to turn green, then re-run `docker compose up --build`. |
| Port allocation error (`address already in use` on `8000`, `8501`, `5000`, `5432`, or `6379`) | Local Uvicorn, Streamlit, Postgres, Redis, or MLflow process is already bound on that port. | Stop the conflicting local process/service, or override `API_PORT`, `DASHBOARD_PORT`, `MLFLOW_PORT`, `POSTGRES_PORT`, or `REDIS_PORT` in `.env`. |
| `backend` stays `starting` or fails health check | PostgreSQL migrations running or bootstrap ML training in progress, or DB credentials mismatch after changing `.env`. | Inspect `docker compose logs -f backend`. If DB password changed after volume creation, run `docker compose down -v` and rebuild. |
| Dashboard shows `Backend API unreachable at http://backend:8000` | `backend` container still initializing or unhealthy. | Check `docker compose ps` and `docker compose logs backend`; `dashboard` waits for `backend` healthcheck via `depends_on`. |
| `MLflow` returns `403 Invalid Host header` | Accessing MLflow via a custom hostname/domain not listed in `MLFLOW_ALLOWED_HOSTS`. | Add the hostname (e.g., `mlflow.example.com:5000`) to `MLFLOW_ALLOWED_HOSTS` in `.env` and restart `mlflow`. |
| Container exit `exec /app/docker/backend-entrypoint.sh: no such file or directory` | CRLF (`\r\n`) line endings checked out by Git on Windows. | Multi-stage `backend.Dockerfile` already runs `sed -i 's/\r$//'`; ensure `.gitattributes` or LF settings preserve Unix line endings. |
