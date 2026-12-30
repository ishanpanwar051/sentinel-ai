---
title: SentinelAI Fraud Detection API
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# SentinelAI — FastAPI Fraud Detection Engine

CPU-optimized FastAPI backend serving:
- Calibrated **XGBoost** (`v20261225.115243`) + **LightGBM** shadow challenger + **Isolation Forest** anomaly scoring
- Causal customer behavioural profiling
- Model-grounded **SHAP** explanations & hypothetical counterfactuals
- Advisory **NetworkX** entity relationship graph
- Cited **TF-IDF SOP** investigation assistant (simulation-only, human-approval gated)
- JWT Auth & RBAC (`admin`, `analyst`, `viewer`), SQLite demo store (`is_synthetic_demo=true`), and MLflow metadata

**Health Check:** `/api/v1/health` · **Swagger Docs:** `/docs`

*Simulation & demo environment only — zero live banking connections. Blocking and model promotion require explicit human approval.*
