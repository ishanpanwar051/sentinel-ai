"""FastAPI rate-limiting dependency backed by Redis sliding window."""

from __future__ import annotations

import jwt
from fastapi import HTTPException, Request, status

from backend.app.core.config import get_settings
from backend.app.core.security import decode_access_token
from backend.app.database.redis_client import redis_service


def _resolve_rate_limit_identity(request: Request) -> str:
    """
    Build deterministic rate-limit bucket identifier.
    Only trusts verified JWT subjects so forged Authorization headers cannot bypass IP limits.
    """
    client_host = request.client.host if request.client else "unknown"
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            try:
                payload = decode_access_token(token)
                sub = str(payload.get("sub") or "").strip()
                if sub:
                    return f"{client_host}:user:{sub}"
            except jwt.PyJWTError:
                pass
    return f"{client_host}:anon"


async def enforce_rate_limit(request: Request) -> None:
    """Enforce per-client sliding-window rate limits via Redis."""
    settings = get_settings()
    identity = _resolve_rate_limit_identity(request)

    allowed, remaining = await redis_service.check_rate_limit(
        identifier=identity,
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    request.state.rate_limit_remaining = remaining
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Rate limit exceeded ({settings.rate_limit_requests} requests / "
                f"{settings.rate_limit_window_seconds}s). Retry later."
            ),
        )
