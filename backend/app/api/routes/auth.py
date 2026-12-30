"""Authentication, registration, and RBAC identity routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_current_user
from backend.app.core.config import get_settings
from backend.app.core.rate_limit import enforce_rate_limit
from backend.app.core.security import (
    UserRole,
    create_access_token,
    hash_password,
    verify_password,
)
from backend.app.database.session import get_db
from backend.app.models.entities import User
from backend.app.schemas.contracts import (
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from backend.app.services.audit_service import record_audit_log

router = APIRouter(prefix="/auth", tags=["Authentication & RBAC"])


async def _authenticate_user(
    db: AsyncSession, email: str, password: str, ip_address: str | None
) -> TokenResponse:
    user = (await db.execute(select(User).where(User.email == email.lower().strip()))).scalar_one_or_none()
    if user is None or not verify_password(password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated.",
        )

    settings = get_settings()
    token = create_access_token(subject=user.email, role=user.role, user_id=user.id)
    await record_audit_log(
        db,
        actor_email=user.email,
        actor_role=user.role,
        user_id=user.id,
        action="USER_LOGIN",
        resource_type="user",
        resource_id=str(user.id),
        ip_address=ip_address,
    )
    await db.commit()
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.access_token_expire_minutes,
        user=UserResponse(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            role=user.role,
            is_active=user.is_active,
            created_at=user.created_at,
        ),
    )


@router.post("/login", response_model=TokenResponse, dependencies=[Depends(enforce_rate_limit)])
async def login_json(
    payload: UserLoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Authenticate with email and password and receive a signed JWT."""
    client_ip = request.client.host if request.client else None
    return await _authenticate_user(db, payload.email, payload.password, client_ip)


@router.post(
    "/token",
    response_model=TokenResponse,
    include_in_schema=False,
    dependencies=[Depends(enforce_rate_limit)],
)
async def login_oauth_form(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """OAuth2 password form login for Swagger UI Authorize integration."""
    client_ip = request.client.host if request.client else None
    return await _authenticate_user(db, form_data.username, form_data.password, client_ip)


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def register_user(
    payload: UserRegisterRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """
    Register a new viewer account (prevents self-escalation to admin/analyst).
    Admin-level role elevation requires an authenticated admin workflow.
    """
    email_norm = payload.email.lower().strip()
    existing = (await db.execute(select(User).where(User.email == email_norm))).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    assigned_role = UserRole.VIEWER.value
    user = User(
        email=email_norm,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role=assigned_role,
        is_active=True,
    )
    db.add(user)
    await db.flush()
    await record_audit_log(
        db,
        actor_email=user.email,
        actor_role=user.role,
        user_id=user.id,
        action="USER_REGISTER",
        resource_type="user",
        resource_id=str(user.id),
        details={"assigned_role": assigned_role},
        ip_address=request.client.host if request.client else None,
    )
    await db.commit()
    await db.refresh(user)
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        is_active=user.is_active,
        created_at=user.created_at,
    )


@router.get("/me", response_model=UserResponse)
async def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the authenticated user's profile and role."""
    return UserResponse(
        id=current_user.id,
        email=current_user.email,
        full_name=current_user.full_name,
        role=current_user.role,
        is_active=current_user.is_active,
        created_at=current_user.created_at,
    )
