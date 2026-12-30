"""JWT token generation/verification, bcrypt password hashing, and RBAC helpers."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

import bcrypt
import jwt

from backend.app.core.config import get_settings


class UserRole(str, Enum):
    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"


def hash_password(plain_password: str) -> str:
    """Hash password with bcrypt and random salt (enforces 72-byte bcrypt ceiling)."""
    pw_bytes = plain_password.encode("utf-8")
    if len(pw_bytes) > 72:
        raise ValueError("Password must not exceed 72 UTF-8 bytes.")
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(pw_bytes, salt)
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify plaintext password against bcrypt digest."""
    try:
        pw_bytes = plain_password.encode("utf-8")
        if len(pw_bytes) > 72:
            return False
        return bcrypt.checkpw(pw_bytes, hashed_password.encode("utf-8"))
    except Exception:
        return False


def _validated_algorithm(alg: str) -> str:
    cleaned = str(alg).strip()
    if not cleaned or cleaned.lower() == "none":
        raise ValueError("Insecure JWT algorithm `'none'` is forbidden.")
    return cleaned


def create_access_token(
    subject: str,
    role: str,
    user_id: int,
    expires_delta: timedelta | None = None,
) -> str:
    """Create signed HS256 JWT access token with issuer and required claims."""
    settings = get_settings()
    alg = _validated_algorithm(settings.jwt_algorithm)
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=settings.access_token_expire_minutes))
    payload: dict[str, Any] = {
        "sub": subject,
        "role": role,
        "uid": user_id,
        "iss": settings.app_name,
        "jti": uuid.uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=alg)


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode and strictly validate JWT signature, issuer, and required claims."""
    settings = get_settings()
    alg = _validated_algorithm(settings.jwt_algorithm)
    return jwt.decode(
        token,
        settings.secret_key,
        algorithms=[alg],
        issuer=settings.app_name,
        options={"require": ["exp", "sub", "iat", "iss"]},
    )
