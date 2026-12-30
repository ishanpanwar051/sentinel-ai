"""ML model performance, SHAP explainability, drift monitoring, MLflow registry, and approval/rollback workflows."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_current_user, get_inference_engine_dep, require_roles
from backend.app.core.config import get_settings
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.core.security import UserRole
from backend.app.database.redis_client import redis_service
from backend.app.database.repositories import ModelRepository
from backend.app.database.session import get_db
from backend.app.models.entities import MLModel, Transaction, User
from backend.app.schemas.contracts import (
    GroundTruthBatchFeedbackRequest,
    GroundTruthFeedbackRequest,
    ModelApprovalSubmitRequest,
    ModelPerformanceResponse,
    ModelPromotionRequest,
    ModelRollbackRequest,
)
from backend.app.services.audit_service import record_audit_log
from backend.app.services.monitoring_service import (
    build_comprehensive_monitoring_report,
    record_ground_truth_label,
)
from ml.explainability.shap_explainer import EXPLANATION_LIMITATIONS
from ml.inference.risk_engine import FraudInferenceEngine
from ml.mlops.monitoring import ModelMonitoringEngine
from ml.mlops.registry import MLflowRegistryService

router = APIRouter(prefix="/models", tags=["Model Management, Explainability & MLOps"])


def _read_json_if_exists(path: Any, default: Any) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


async def _get_model_or_404(
    db: AsyncSession, model_id: int, detail: str = "Model not found."
) -> MLModel:
    target = await ModelRepository(db).get_by_id(model_id)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)
    return target


def _registry_service() -> MLflowRegistryService:
    settings = get_settings()
    return MLflowRegistryService(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
        registered_model_name=settings.active_model_name,
        models_dir=settings.model_artifacts_dir,
    )


async def _activate_model_version(
    *,
    db: AsyncSession,
    target: MLModel,
    prior_active_new_status: str,
    audit_action: str,
    current_user: User,
    request: Request,
    inference_engine: FraudInferenceEngine,
    mlflow_alias: str,
    mlflow_demote_alias: str,
    notes: str | None,
    min_pr_auc: float = 0.40,
) -> dict[str, Any]:
    """Shared governance activation helper enforcing strict gates & atomic bundle-before-DB swap."""
    test_metric = next((m for m in target.metrics if m.split_name == "test"), None)
    metric_dict = (
        {
            "pr_auc": test_metric.pr_auc,
            "roc_auc": test_metric.roc_auc,
            "recall": test_metric.recall,
            "false_positive_rate": test_metric.false_positive_rate,
            "brier_score": test_metric.brier_score,
            "ece": test_metric.ece,
        }
        if test_metric
        else None
    )
    registry = _registry_service()
    passed, reasons = registry.validate_promotion_candidate(
        metric_dict,
        model_family=target.model_family,
        min_pr_auc=min_pr_auc,
    )
    if not passed:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Target model failed mandatory validation gate: {'; '.join(reasons)}",
        )

    # Stage & SHA-256 verify bundle FIRST (avoid DB/bundle split-brain)
    active_bundle_path = get_settings().model_artifacts_dir / "sentinel_model_bundle.joblib"
    try:
        bundle_stage = registry.stage_bundle_version(
            target.model_version,
            active_bundle_path=active_bundle_path,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Bundle integrity verification/staging failed; DB state unchanged: {exc}",
        ) from exc

    current_actives = (
        (await db.execute(select(MLModel).where(MLModel.approval_status == "approved_active")))
        .scalars()
        .all()
    )
    demoted_ids: list[int] = []
    for m in current_actives:
        if m.id != target.id:
            m.approval_status = prior_active_new_status
            demoted_ids.append(m.id)

    now = datetime.now(timezone.utc)
    target.approval_status = "approved_active"
    target.approved_by_email = current_user.email
    target.approved_at = now

    try:
        mlflow_sync = registry.sync_version_governance(
            run_id=target.mlflow_run_id,
            approval_status="approved_active",
            actor_email=current_user.email,
            alias=mlflow_alias,
            demote_previous_alias=mlflow_demote_alias,
            extra_tags={"action": audit_action},
            notes=notes,
        )
    except Exception as exc:
        mlflow_sync = {"synced": False, "reason": str(exc)}

    await record_audit_log(
        db,
        actor_email=current_user.email,
        actor_role=current_user.role,
        user_id=current_user.id,
        action=audit_action,
        resource_type="ml_model",
        resource_id=str(target.id),
        details={
            "model_name": target.model_name,
            "model_version": target.model_version,
            "pr_auc": test_metric.pr_auc if test_metric else None,
            "demoted_model_ids": demoted_ids,
            "demoted_status": prior_active_new_status,
            "mlflow_sync": mlflow_sync,
            "bundle_stage": bundle_stage,
            "notes": notes,
        },
        ip_address=request.client.host if request.client else None,
    )
    try:
        await db.commit()
    except Exception:
        # Restore prior active bundle backup if DB commit fails
        backup_path = get_settings().model_artifacts_dir / "versions" / ".backup" / "previous_active_bundle.joblib"
        if bundle_stage.get("swapped") and backup_path.exists():
            import shutil

            shutil.copy2(backup_path, active_bundle_path)
        raise

    if bundle_stage.get("swapped"):
        inference_engine.load(force_reload=True)
    await redis_service.invalidate_model_cache()

    return {
        "status": "approved_active",
        "model_id": target.id,
        "model_name": target.model_name,
        "model_version": target.model_version,
        "demoted_model_ids": demoted_ids,
        "mlflow_sync": mlflow_sync,
        "bundle_stage": bundle_stage,
        "approved_by": current_user.email,
        "approved_at": now.isoformat(),
    }


@router.get(
    "/performance",
    response_model=ModelPerformanceResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def get_models_performance(
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> ModelPerformanceResponse:
    """Return real evaluated model metrics, curves, SMOTE CV benchmark, global SHAP, and EDA."""
    cached = await redis_service.get_json("models:performance")
    if cached is not None:
        return ModelPerformanceResponse(**cached)

    settings = get_settings()
    model_rows = await ModelRepository(db).list_with_metrics()

    comp_json = _read_json_if_exists(settings.model_artifacts_dir / "model_comparison.json", {})
    global_shap = _read_json_if_exists(settings.model_artifacts_dir / "global_shap_importance.json", [])
    eda_summary = _read_json_if_exists(settings.model_artifacts_dir / "eda_summary.json", {})

    formatted_models: list[dict[str, Any]] = []
    active_model: dict[str, Any] | None = None

    for m in model_rows:
        test_m = next((mt for mt in m.metrics if mt.split_name == "test"), None)
        val_m = next((mt for mt in m.metrics if mt.split_name == "validation"), None)
        item = {
            "id": m.id,
            "model_name": m.model_name,
            "model_version": m.model_version,
            "algorithm": m.algorithm,
            "model_family": m.model_family,
            "imbalance_strategy": m.imbalance_strategy,
            "mlflow_run_id": m.mlflow_run_id,
            "dataset_name": m.dataset_name,
            "is_synthetic_data": m.is_synthetic_data,
            "is_calibrated": m.is_calibrated,
            "calibration_method": m.calibration_method,
            "decision_threshold": m.decision_threshold,
            "approval_status": m.approval_status,
            "approved_by": m.approved_by_email,
            "approved_at": m.approved_at.isoformat() if m.approved_at else None,
            "created_at": m.created_at.isoformat() if m.created_at else None,
            "test_metrics": {
                "precision": test_m.precision,
                "recall": test_m.recall,
                "f1_score": test_m.f1_score,
                "roc_auc": test_m.roc_auc,
                "pr_auc": test_m.pr_auc,
                "false_positive_rate": test_m.false_positive_rate,
                "brier_score": test_m.brier_score,
                "ece": test_m.ece,
                "cv_pr_auc": test_m.cv_pr_auc,
                "confusion_matrix": test_m.confusion_matrix,
                "curves": test_m.curves,
            }
            if test_m
            else None,
            "validation_metrics": {
                "precision": val_m.precision,
                "recall": val_m.recall,
                "f1_score": val_m.f1_score,
                "roc_auc": val_m.roc_auc,
                "pr_auc": val_m.pr_auc,
                "false_positive_rate": val_m.false_positive_rate,
            }
            if val_m
            else None,
        }
        formatted_models.append(item)
        if m.approval_status == "approved_active" and active_model is None:
            active_model = item

    resp = ModelPerformanceResponse(
        active_model=active_model,
        models=formatted_models,
        smote_cv_benchmark=comp_json.get("smote_cv_benchmark", {}),
        dataset_metadata=comp_json.get("dataset_metadata", {}),
        global_shap_importance=global_shap,
        eda_summary=eda_summary,
    )
    await redis_service.set_json("models:performance", resp.model_dump(), ttl_seconds=60)
    return resp


@router.get("/explainability/global", dependencies=[Depends(enforce_rate_limit)])
async def get_global_shap_importance(
    _: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Return global SHAP feature importance computed on held-out evaluation samples."""
    settings = get_settings()
    global_shap = _read_json_if_exists(settings.model_artifacts_dir / "global_shap_importance.json", [])
    return {
        "features": global_shap,
        "available": len(global_shap) > 0,
        "limitations": list(EXPLANATION_LIMITATIONS),
    }


@router.get("/integrity", dependencies=[Depends(enforce_rate_limit)])
async def get_active_model_integrity(
    _: User = Depends(get_current_user),
    inference_engine: FraudInferenceEngine = Depends(get_inference_engine_dep),
) -> dict[str, Any]:
    """Return active model SHA-256 integrity manifest, shadow challenger, and dataset fingerprint."""
    meta = inference_engine.get_model_metadata()
    return {
        "model_name": meta.get("model_name"),
        "model_version": meta.get("model_version"),
        "shadow_model_name": meta.get("shadow_model_name"),
        "calibration_method": meta.get("calibration_method"),
        "integrity": inference_engine.get_integrity_report(),
    }


@router.get("/drift", dependencies=[Depends(enforce_rate_limit)])
async def get_data_drift_report(
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Compute live PSI & KS data drift (+ categorical TVD & Page-Hinkley status) vs training baseline."""
    settings = get_settings()
    ref_stats = _read_json_if_exists(settings.model_artifacts_dir / "reference_stats.json", None)
    recent_rows = (
        (
            await db.execute(
                select(Transaction).order_by(desc(Transaction.timestamp)).limit(1000)
            )
        )
        .scalars()
        .all()
    )
    feature_dicts = [r.engineered_features for r in recent_rows if r.engineered_features]
    live_df = pd.DataFrame(feature_dicts) if feature_dicts else pd.DataFrame()
    return ModelMonitoringEngine().evaluate_drift(ref_stats, live_df, min_samples=15)


@router.get("/monitoring", dependencies=[Depends(enforce_rate_limit)])
async def get_model_monitoring_overview(
    db: AsyncSession = Depends(get_db),
    _: User = Depends(get_current_user),
    inference_engine: FraudInferenceEngine = Depends(get_inference_engine_dep),
) -> dict[str, Any]:
    """
    Comprehensive production monitoring report covering prediction distribution, data & feature drift,
    API & inference latency, API errors, alert disposition outcomes, and labeled recall/FPR.
    """
    return await build_comprehensive_monitoring_report(db, inference_engine)


@router.post("/monitoring/feedback", dependencies=[Depends(enforce_rate_limit)])
async def submit_ground_truth_feedback(
    payload: GroundTruthFeedbackRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
) -> dict[str, Any]:
    """Record a verified post-transaction ground-truth label for delayed recall & FPR calculation."""
    client_ip = request.client.host if request.client else None
    return await record_ground_truth_label(
        db,
        transaction_id=payload.transaction_id,
        actual_is_fraud=payload.actual_is_fraud,
        label_source=payload.label_source,
        actor_email=current_user.email,
        actor_role=current_user.role,
        user_id=current_user.id,
        notes=payload.notes,
        client_ip=client_ip,
    )


@router.post("/monitoring/feedback/batch", dependencies=[Depends(enforce_rate_limit)])
async def submit_ground_truth_feedback_batch(
    payload: GroundTruthBatchFeedbackRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
) -> dict[str, Any]:
    """Record multiple verified ground-truth fraud labels in one transaction."""
    client_ip = request.client.host if request.client else None
    recorded = []
    for item in payload.labels:
        res = await record_ground_truth_label(
            db,
            transaction_id=item.transaction_id,
            actual_is_fraud=item.actual_is_fraud,
            label_source=item.label_source,
            actor_email=current_user.email,
            actor_role=current_user.role,
            user_id=current_user.id,
            notes=item.notes,
            client_ip=client_ip,
            commit=False,
        )
        recorded.append(res)
    await db.commit()
    return {"total_labeled": len(recorded), "items": recorded}


@router.get("/mlflow/runs", dependencies=[Depends(enforce_rate_limit)])
async def list_mlflow_experiment_runs(
    limit: int = Query(default=25, ge=1, le=100),
    _: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Query real MLflow experiment runs, hyperparameters, evaluation metrics, and artifact URIs."""
    registry = _registry_service()
    runs_data = registry.list_experiment_runs(limit=limit)
    runs_data["comparison"] = registry.compare_runs(limit=limit)
    return runs_data


@router.get("/mlflow/registry", dependencies=[Depends(enforce_rate_limit)])
async def list_mlflow_model_registry(
    _: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Query MLflow Registered Model versions, aliases, governance tags, and run metrics."""
    registry = _registry_service()
    versions = registry.list_registered_versions()
    return {
        "registered_model_name": registry.registered_model_name,
        "tracking_uri": registry.tracking_uri,
        "total_versions": len(versions),
        "versions": versions,
    }


@router.post("/{model_id}/submit-approval", dependencies=[Depends(enforce_rate_limit)])
async def submit_model_for_approval(
    model_id: int,
    payload: ModelApprovalSubmitRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
) -> dict[str, Any]:
    """Move a validated candidate model into `pending_approval` queue for Admin sign-off."""
    target = await _get_model_or_404(db, model_id)

    if target.approval_status == "approved_active":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model is already `approved_active`.",
        )

    test_m = next((m for m in target.metrics if m.split_name == "test"), None)
    passed, reasons = _registry_service().validate_promotion_candidate(
        {
            "pr_auc": test_m.pr_auc,
            "roc_auc": test_m.roc_auc,
            "recall": test_m.recall,
            "false_positive_rate": test_m.false_positive_rate,
            "brier_score": test_m.brier_score,
            "ece": test_m.ece,
        }
        if test_m
        else None,
        model_family=target.model_family,
    )
    if not passed:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Candidate fails validation gate for approval submission: {'; '.join(reasons)}",
        )

    target.approval_status = "pending_approval"
    await record_audit_log(
        db,
        actor_email=current_user.email,
        actor_role=current_user.role,
        user_id=current_user.id,
        action="MODEL_SUBMITTED_FOR_APPROVAL",
        resource_type="ml_model",
        resource_id=str(target.id),
        details={
            "model_name": target.model_name,
            "model_version": target.model_version,
            "notes": payload.notes,
        },
        ip_address=request.client.host if request.client else None,
    )
    await db.commit()
    await redis_service.invalidate_model_cache()
    return {
        "status": "pending_approval",
        "model_id": target.id,
        "model_name": target.model_name,
        "model_version": target.model_version,
        "submitted_by": current_user.email,
    }


@router.post("/{model_id}/promote", dependencies=[Depends(enforce_rate_limit)])
async def promote_model_with_approval(
    model_id: int,
    payload: ModelPromotionRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
    inference_engine: FraudInferenceEngine = Depends(get_inference_engine_dep),
) -> dict[str, Any]:
    """
    Human-gated model governance approval: never auto-deploys without validation & admin approval.
    """
    if not payload.confirm_validation_passed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model promotion requires explicit confirmation (`confirm_validation_passed=true`).",
        )

    target = await _get_model_or_404(db, model_id)

    return await _activate_model_version(
        db=db,
        target=target,
        prior_active_new_status="archived",
        audit_action="MODEL_PROMOTION_APPROVED",
        current_user=current_user,
        request=request,
        inference_engine=inference_engine,
        mlflow_alias="champion",
        mlflow_demote_alias="previous_stable",
        notes=payload.notes,
    )


@router.post("/{model_id}/rollback", dependencies=[Depends(enforce_rate_limit)])
async def rollback_to_model_version(
    model_id: int,
    payload: ModelRollbackRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
    inference_engine: FraudInferenceEngine = Depends(get_inference_engine_dep),
) -> dict[str, Any]:
    """
    Human-gated rollback strategy: restores a previously validated model version (`archived` or
    `evaluated`) to `approved_active`, marks the displaced active model `rolled_back`, syncs MLflow
    aliases, reloads archived bundle when present, and writes an audit trail.
    """
    if not payload.confirm_rollback:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model rollback requires explicit human confirmation (`confirm_rollback=true`).",
        )

    target = await _get_model_or_404(db, model_id, detail="Rollback target model not found.")
    if target.approval_status == "approved_active":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Target model is already `approved_active`.",
        )

    return await _activate_model_version(
        db=db,
        target=target,
        prior_active_new_status="rolled_back",
        audit_action="MODEL_ROLLBACK_EXECUTED",
        current_user=current_user,
        request=request,
        inference_engine=inference_engine,
        mlflow_alias="champion",
        mlflow_demote_alias="rolled_back",
        notes=payload.reason,
    )
