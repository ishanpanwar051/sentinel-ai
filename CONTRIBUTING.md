# Contributing to SentinelAI (`CONTRIBUTING.md`)

Thank you for your interest in contributing to SentinelAI. Follow these engineering standards to preserve correctness, causal anti-leakage guarantees, security controls, and test coverage.

---

## 1. Local Development Setup

Requires Python `3.12+` (CPU-only; no GPU required):

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:     source .venv/bin/activate

pip install -r requirements.txt
```

Verify the existing codebase before making edits:

```bash
ruff check backend ml dashboard scripts tests
pytest -v --tb=short
```

---

## 2. Engineering & ML Invariants (Non-Negotiable)

1. **Zero Data Leakage:**
   - Never fit imputers, scalers, encoders, outlier bounds, or feature selectors on validation/test data.
   - Never run SMOTE outside training CV folds (`imblearn.pipeline.Pipeline` inside `StratifiedKFold` / temporal splits only).
   - Keep `compute_behavioural_features_for_tx()` in `ml/features/behavioural.py` strictly shared between training and online inference, using `t_prior < t_current` exclusively.
2. **Honest Metrics & Provenance:**
   - Never optimize or select models by raw accuracy under class imbalance; rank by Validation PR-AUC (`average_precision`).
   - Distinguish `fraud_probability` (calibrated) from `risk_score` (`0–100` composite operational index).
   - Never invent unavailable operational fields on public datasets or synthesize missing customer histories (`behavioural_analysis_available=false` on cold start).
3. **Human-Gated Governance & Simulation Policy:**
   - Never bypass explicit human confirmation for `simulated_blocked` alert decisions (`confirm_human_approval=true`) or admin model promotion/rollback (`confirm_validation_passed=true` / `confirm_rollback=true`).
4. **No Hardcoded Mocks in Production Paths:**
   - All dashboard pages must query FastAPI via `SentinelAPIClient` with proper loading, empty, and error states.

---

## 3. Code Style & Testing Standards

- **Formatting & Linting:** `pyproject.toml` configures Ruff (`line-length = 100`, `target-version = "py312"`, rules `E, F, I, W`). Ensure `ruff check backend ml dashboard scripts tests` exits `0`.
- **Migrations:** Any SQLAlchemy schema change in `backend/app/models/entities.py` must be paired with an Alembic migration in `backend/alembic/versions/` and tested cleanly (`alembic -c backend/alembic.ini upgrade head`).
- **Docker Entrypoint:** Preserve Unix **LF** line endings on `docker/backend-entrypoint.sh` (enforced via `.gitattributes` and CI).
- **Tests Required:** Every change must add or update unit/integration tests under `tests/`. Full `pytest -v --tb=short` must pass cleanly without skipping regressions.
- **CI/CD Verification:** Pull requests targeting `main`/`master` trigger `.github/workflows/ci.yml` (`lint-and-test` + `docker-validation`).

---

## 4. Pull Request Checklist

- [ ] Code is clean, typed, and free of unused imports or duplicated logic.
- [ ] `ruff check backend ml dashboard scripts tests` passes cleanly.
- [ ] `pytest -v --tb=short` passes with zero failures.
- [ ] `docker compose config --quiet` validates cleanly.
- [ ] Relevant documentation (`README.md`, `ARCHITECTURE.md`, `API_DOCUMENTATION.md`, `MODEL_CARD.md`, `SECURITY.md`) is updated if interfaces or metrics changed.
