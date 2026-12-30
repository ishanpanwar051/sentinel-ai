"""Fraud Investigation Assistant route (Analyst/Admin only, strictly evidence-grounded)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from pydantic import BaseModel, Field

from backend.app.api.deps import get_current_user, require_roles
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.core.security import UserRole
from backend.app.database.session import get_db
from backend.app.models.entities import User
from backend.app.services.assistant_chat import answer_assistant_query
from backend.app.services.assistant_service import run_investigation_assistant
from backend.app.services.auto_stream import auto_stream_service

router = APIRouter(prefix="/assistant", tags=["Fraud Investigation Assistant"])


class AssistantChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=600)


@router.post("/chat", dependencies=[Depends(enforce_rate_limit)])
async def chat_with_assistant(
    payload: AssistantChatRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
) -> dict:
    """Answer analyst questions directly from stored DB transactions, alerts & baselines."""
    return await answer_assistant_query(
        db,
        message=payload.message,
        actor_email=current_user.email,
        actor_role=current_user.role,
        user_id=current_user.id,
        client_ip=request.client.host if request.client else None,
    )


@router.get("/brief/{transaction_id}", dependencies=[Depends(enforce_rate_limit)])
async def get_cached_brief(
    transaction_id: str,
    _: User = Depends(get_current_user),
) -> dict:
    """Return an auto-generated investigation brief if ready (no LLM/blocking action)."""
    cached = auto_stream_service.get_cached_brief(transaction_id)
    if cached is None:
        return {"available": False, "transaction_id": transaction_id}
    return {"available": True, **cached}


@router.post("/investigate/{transaction_id}", dependencies=[Depends(enforce_rate_limit)])
async def investigate_transaction(
    transaction_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_roles(UserRole.ADMIN, UserRole.ANALYST)),
) -> dict:
    """Generate a cited factual investigation brief with policy SOP retrieval (no auto-blocking)."""
    brief = await run_investigation_assistant(
        db,
        transaction_id=transaction_id,
        actor_email=current_user.email,
        actor_role=current_user.role,
        user_id=current_user.id,
        client_ip=request.client.host if request.client else None,
    )
    auto_stream_service.cache_brief(transaction_id, brief)
    return brief
