"""Application settings loaded safely from environment variables."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    """Typed runtime settings for SentinelAI API."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = Field(default="development", alias="ENVIRONMENT")
    app_name: str = Field(default="SentinelAI", alias="APP_NAME")
    app_version: str = Field(default="1.0.0", alias="APP_VERSION")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # JWT Security
    secret_key: str = Field(
        default="dev-only-insecure-secret-key-replace-before-production-64chars",
        alias="SECRET_KEY",
    )
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    access_token_expire_minutes: int = Field(default=60, alias="ACCESS_TOKEN_EXPIRE_MINUTES")

    # Database
    database_url: str = Field(
        default=f"sqlite+aiosqlite:///{(ROOT_DIR / 'sentinel_local.db').as_posix()}",
        alias="DATABASE_URL",
    )
    db_pool_size: int = Field(default=10, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=20, alias="DB_MAX_OVERFLOW")

    # Redis
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    rate_limit_requests: int = Field(default=120, alias="RATE_LIMIT_REQUESTS")
    rate_limit_window_seconds: int = Field(default=60, alias="RATE_LIMIT_WINDOW_SECONDS")

    # MLflow & Models
    mlflow_tracking_uri: str = Field(
        default=f"sqlite:///{(ROOT_DIR / 'mlruns' / 'mlflow.db').as_posix()}",
        alias="MLFLOW_TRACKING_URI",
    )
    mlflow_experiment_name: str = Field(
        default="SentinelAI-Fraud-Detection", alias="MLFLOW_EXPERIMENT_NAME"
    )
    model_artifacts_dir: Path = Field(
        default=ROOT_DIR / "models", alias="MODEL_ARTIFACTS_DIR"
    )
    active_model_name: str = Field(
        default="SentinelAI_Fraud_Detector", alias="ACTIVE_MODEL_NAME"
    )

    # CORS & Demo
    cors_origins: str = Field(
        default="http://localhost:8501,http://127.0.0.1:8501,http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )
    cors_origin_regex: str | None = Field(default=None, alias="CORS_ORIGIN_REGEX")
    demo_mode: bool = Field(default=True, alias="DEMO_MODE")
    seed_demo_users: bool = Field(default=True, alias="SEED_DEMO_USERS")
    enable_demo_auto_stream: bool = Field(default=True, alias="ENABLE_DEMO_AUTO_STREAM")
    auto_stream_interval_seconds: float = Field(default=10.0, alias="AUTO_STREAM_INTERVAL_SECONDS")
    auto_stream_max_events: int = Field(default=200, alias="AUTO_STREAM_MAX_EVENTS")
    default_admin_email: str = Field(default="admin@sentinelai.dev", alias="DEFAULT_ADMIN_EMAIL")
    default_admin_password: str = Field(default="SentinelAdmin!2026", alias="DEFAULT_ADMIN_PASSWORD")
    default_analyst_email: str = Field(
        default="analyst@sentinelai.dev", alias="DEFAULT_ANALYST_EMAIL"
    )
    default_analyst_password: str = Field(
        default="SentinelAnalyst!2026", alias="DEFAULT_ANALYST_PASSWORD"
    )
    default_viewer_email: str = Field(default="viewer@sentinelai.dev", alias="DEFAULT_VIEWER_EMAIL")
    default_viewer_password: str = Field(
        default="SentinelViewer!2026", alias="DEFAULT_VIEWER_PASSWORD"
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _clean_cors(cls, v: str) -> str:
        return str(v).strip()

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def validate_production_security(self) -> None:
        if self.jwt_algorithm.strip().lower() == "none":
            raise RuntimeError("Refusing to start with insecure JWT_ALGORITHM=none.")
        if self.environment.lower() == "production":
            if (
                "dev-only-insecure" in self.secret_key
                or len(self.secret_key.strip()) < 32
            ):
                raise RuntimeError(
                    "Refusing to start in production with weak/default SECRET_KEY (>= 32 chars required)."
                )
            if self.demo_mode:
                raise RuntimeError("Refusing to start in production with DEMO_MODE=true.")
            if self.seed_demo_users:
                raise RuntimeError("Refusing to start in production with SEED_DEMO_USERS=true.")
            default_pws = {"SentinelAdmin!2026", "SentinelAnalyst!2026", "SentinelViewer!2026"}
            if (
                self.default_admin_password in default_pws
                or self.default_analyst_password in default_pws
                or self.default_viewer_password in default_pws
            ):
                raise RuntimeError("Refusing to start in production with hardcoded default demo passwords.")
        elif "dev-only-insecure" in self.secret_key:
            logging.getLogger("sentinel.security").warning(
                "Running with development SECRET_KEY. Replace SECRET_KEY before production deployment."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
