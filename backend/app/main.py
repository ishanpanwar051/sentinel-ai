"""SentinelAI FastAPI Application entrypoint with lifespan, middleware, and error handling."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.router import api_v1_router
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.database.init_db import bootstrap_all
from backend.app.database.redis_client import redis_service
from backend.app.database.session import engine
from backend.app.services.auto_stream import auto_stream_service
from backend.app.services.monitoring_service import record_api_telemetry
from backend.app.services.prediction_service import get_inference_engine

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("sentinel.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.validate_production_security()
    await bootstrap_all()
    await redis_service.connect()
    try:
        get_inference_engine().load()
        logger.info("SentinelAI ML inference bundle loaded successfully.")
    except FileNotFoundError as exc:
        logger.warning("ML bundle not yet trained: %s", exc)
    auto_stream_service.start_if_allowed()
    yield
    await auto_stream_service.stop()
    await redis_service.close()
    await engine.dispose()


app = FastAPI(
    title="SentinelAI – Intelligent Fraud Detection API",
    version=settings.app_version,
    description=(
        "Production-oriented financial fraud detection API featuring calibrated ML scoring, "
        "unsupervised anomaly detection, causal customer behavioural profiling, SHAP Explainable AI, "
        "PostgreSQL + Redis persistence, and human-in-the-loop simulated alert governance."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=settings.cors_origin_regex,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID", "Accept"],
    expose_headers=["X-RateLimit-Remaining", "X-Request-ID", "X-Process-Time-Ms"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:12])
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    record_api_telemetry(request.method, request.url.path, response.status_code, elapsed_ms)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
    if request.url.scheme == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    remaining = getattr(request.state, "rate_limit_remaining", None)
    if remaining is not None:
        response.headers["X-RateLimit-Remaining"] = str(remaining)
    logger.info(
        "http_request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": elapsed_ms,
        },
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    encoded_errors = jsonable_encoder(exc.errors())
    summary_parts = []
    for err in encoded_errors[:3]:
        loc = ".".join(str(part) for part in err.get("loc", []) if part != "body")
        msg = str(err.get("msg", "Invalid value")).removeprefix("Value error, ")
        summary_parts.append(f"{loc}: {msg}" if loc else msg)
    summary_suffix = f" ({'; '.join(summary_parts)})" if summary_parts else ""
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": f"Input payload failed schema validation{summary_suffix}",
            "details": encoded_errors,
            "path": request.url.path,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "http_error",
            "message": exc.detail,
            "path": request.url.path,
        },
    )


@app.exception_handler(SQLAlchemyError)
async def database_exception_handler(request: Request, exc: SQLAlchemyError) -> JSONResponse:
    logger.exception("Database operation failed at %s", request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=503,
        content={
            "error": "database_unavailable",
            "message": "Database service error; operation could not be completed cleanly.",
            "path": request.url.path,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception at %s", request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "An unexpected internal error occurred.",
            "path": request.url.path,
        },
    )


app.include_router(api_v1_router)


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/v1/health",
    }
