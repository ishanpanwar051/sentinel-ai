"""Database schema initialization, RBAC user bootstrap, and evaluated model metric sync."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import get_settings
from backend.app.core.security import UserRole, hash_password
from backend.app.database.session import AsyncSessionLocal, Base, engine
from backend.app.models.entities import MLModel, ModelMetric, User

logger = logging.getLogger("sentinel.init_db")


async def init_database_schema() -> None:
    """Create all 8 SentinelAI tables if absent."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def seed_default_users(db: AsyncSession) -> None:
    """Seed RBAC demo accounts when database has zero users and SEED_DEMO_USERS=true."""
    settings = get_settings()
    if not settings.seed_demo_users:
        return
    user_count = (await db.execute(select(func.count()).select_from(User))).scalar_one()
    if user_count > 0:
        return

    default_users = [
        User(
            email=settings.default_admin_email,
            full_name="Sentinel Admin",
            hashed_password=hash_password(settings.default_admin_password),
            role=UserRole.ADMIN.value,
            is_active=True,
        ),
        User(
            email=settings.default_analyst_email,
            full_name="Senior Fraud Analyst",
            hashed_password=hash_password(settings.default_analyst_password),
            role=UserRole.ANALYST.value,
            is_active=True,
        ),
        User(
            email=settings.default_viewer_email,
            full_name="Risk Operations Viewer",
            hashed_password=hash_password(settings.default_viewer_password),
            role=UserRole.VIEWER.value,
            is_active=True,
        ),
    ]
    db.add_all(default_users)
    await db.commit()
    logger.info("Bootstrapped default RBAC users (admin, analyst, viewer).")


async def sync_evaluated_models_from_disk(db: AsyncSession) -> None:
    """Sync real evaluated model metrics from models/model_comparison.json into PostgreSQL."""
    settings = get_settings()
    comp_path = settings.model_artifacts_dir / "model_comparison.json"
    if not comp_path.exists():
        logger.warning("model_comparison.json not found at %s; skipping model table sync.", comp_path)
        return

    payload = json.loads(comp_path.read_text(encoding="utf-8"))
    version = str(payload.get("model_version", "v1"))
    champion = str(payload.get("champion_model", ""))
    dataset_meta = payload.get("dataset_metadata", {})

    existing_count = (
        await db.execute(
            select(func.count()).select_from(MLModel).where(MLModel.model_version == version)
        )
    ).scalar_one()
    if existing_count > 0:
        return

    # Preserve ML governance invariant: never auto-promote when an active model already exists
    has_active = (
        await db.execute(
            select(func.count()).select_from(MLModel).where(MLModel.approval_status == "approved_active")
        )
    ).scalar_one() > 0

    for m in payload.get("models", []):
        is_champ = m["model_name"] == champion
        activate_on_boot = bool(is_champ and not has_active)
        cal_metrics = m.get("calibrated_test_metrics") if is_champ else None
        model_row = MLModel(
            model_name=m["model_name"],
            model_version=version,
            algorithm=m["model_name"],
            model_family=m["model_family"],
            imbalance_strategy=m["imbalance_strategy"],
            mlflow_run_id=m.get("mlflow_run_id") or (payload.get("mlflow_run_id") if is_champ else None),
            dataset_name=str(dataset_meta.get("dataset_name", "unknown")),
            is_synthetic_data=bool(dataset_meta.get("is_synthetic", True)),
            is_calibrated=bool(cal_metrics is not None),
            calibration_method=payload.get("calibration_method") if is_champ else None,
            decision_threshold=float(
                (cal_metrics or m["test_metrics"]).get("threshold", 0.5)
            ),
            approval_status="approved_active" if activate_on_boot else "evaluated",
            approved_by_email="initial_validation_gate" if activate_on_boot else None,
            approved_at=datetime.now(timezone.utc) if activate_on_boot else None,
        )
        db.add(model_row)
        await db.flush()

        for split_label, split_dict in (
            ("validation", m.get("validation_metrics")),
            ("test", cal_metrics or m.get("test_metrics")),
        ):
            if not split_dict:
                continue
            metric_row = ModelMetric(
                model_id=model_row.id,
                split_name=split_label,
                precision=float(split_dict["precision"]),
                recall=float(split_dict["recall"]),
                f1_score=float(split_dict["f1_score"]),
                roc_auc=float(split_dict["roc_auc"]),
                pr_auc=float(split_dict["pr_auc"]),
                false_positive_rate=float(split_dict["false_positive_rate"]),
                brier_score=split_dict.get("brier_score"),
                ece=split_dict.get("ece"),
                cv_pr_auc=m.get("cv_pr_auc"),
                confusion_matrix=split_dict.get("confusion_matrix", {}),
                curves=split_dict.get("curves", {}),
            )
            db.add(metric_row)

    await db.commit()
    logger.info("Synced %d evaluated models (version %s) to DB.", len(payload.get("models", [])), version)


async def bootstrap_all() -> None:
    """Run startup DB initialization and idempotent bootstrap."""
    await init_database_schema()
    async with AsyncSessionLocal() as session:
        await seed_default_users(session)
        await sync_evaluated_models_from_disk(session)
