"""FastAPI authentication and role-based access control dependencies."""

from __future__ import annotations

from collections.abc import Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.security import UserRole, decode_access_token
from backend.app.database.session import get_db
from backend.app.models.entities import User
from backend.app.services.prediction_service import get_inference_engine
from ml.inference.risk_engine import FraudInferenceEngine

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Validate Bearer JWT and return active database user."""
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = decode_access_token(token)
        email = payload.get("sub")
        if not email:
            raise credentials_exc
    except jwt.PyJWTError as exc:
        raise credentials_exc from exc

    user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if user is None or not user.is_active:
        raise credentials_exc
    return user


def require_roles(*allowed_roles: UserRole) -> Callable[[User], User]:
    """Dependency enforcing Role-Based Access Control (admin / analyst / viewer)."""
    allowed_values = {r.value for r in allowed_roles}

    async def _role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_values:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user.role}' lacks permission for this action. Required: {sorted(allowed_values)}.",
            )
        return current_user

    return _role_checker


def get_inference_engine_dep() -> FraudInferenceEngine:
    """FastAPI dependency provider for the central FraudInferenceEngine."""
    return get_inference_engine()
