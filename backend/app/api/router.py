"""Top-level API v1 router aggregating all SentinelAI endpoint groups."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.routes import (
    alerts,
    analytics,
    assistant,
    auth,
    customers,
    graph,
    health,
    models_mgmt,
    transactions,
)

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(transactions.router)
api_v1_router.include_router(alerts.router)
api_v1_router.include_router(analytics.router)
api_v1_router.include_router(customers.router)
api_v1_router.include_router(graph.router)
api_v1_router.include_router(assistant.router)
api_v1_router.include_router(models_mgmt.router)
