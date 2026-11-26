"""Security utilities for authentication and authorization."""

import hashlib
import math
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any, Optional
from uuid import uuid4

import bcrypt
import jwt
from fastapi import HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.config import get_settings

settings = get_settings()

# bcrypt only considers the first 72 bytes. Reject longer inputs rather than
# silently truncating them and making distinct passwords interchangeable.
_BCRYPT_MAX_BYTES = 72
_RESERVED_CLAIMS = frozenset({"sub", "exp", "jti", "type", "iss", "aud", "nbf", "iat"})

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login", auto_error=False)


class PasswordTooLongError(ValueError):
    """Raised when a password exceeds bcrypt's byte limit."""


def generate_api_key() -> str:
    """Generate a raw API key; callers must persist only its hash."""
    return f"lexora_{secrets.token_urlsafe(32)}"


def hash_api_key(raw_key: str) -> str:
    """Return the stable SHA-256 digest used to look up an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _password_bytes(password: str) -> bytes:
    encoded = password.encode("utf-8")
    if len(encoded) > _BCRYPT_MAX_BYTES:
        raise PasswordTooLongError("Password must not exceed 72 UTF-8 bytes")
    return encoded


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password without truncating inputs to bcrypt's limit."""
    try:
        return bcrypt.checkpw(_password_bytes(plain_password), hashed_password.encode("utf-8"))
    except (PasswordTooLongError, ValueError, TypeError):
        return False


def get_password_hash(password: str) -> str:
    """Hash a password using bcrypt, rejecting oversized inputs."""
    return bcrypt.hashpw(_password_bytes(password), bcrypt.gensalt()).decode("utf-8")


def _encode_token(payload: dict[str, Any]) -> str:
    return jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)


def create_access_token(
    subject: str | Any,
    expires_delta: Optional[timedelta] = None,
    additional_claims: Optional[dict[str, Any]] = None,
) -> str:
    """Create an access JWT; callers cannot replace its reserved claims."""
    if expires_delta is None:
        expires_delta = timedelta(minutes=settings.access_token_expire_minutes)

    to_encode = dict(additional_claims or {})
    to_encode = {key: value for key, value in to_encode.items() if key not in _RESERVED_CLAIMS}
    to_encode.update(
        sub=str(subject),
        type="access",
        jti=str(uuid4()),
        exp=datetime.now(UTC) + expires_delta,
    )
    return _encode_token(to_encode)


def create_refresh_token(subject: str | Any) -> str:
    """Create a refresh JWT with a unique id for single-use rotation."""
    return _encode_token(
        {
            "sub": str(subject),
            "type": "refresh",
            "jti": str(uuid4()),
            "exp": datetime.now(UTC) + timedelta(days=settings.refresh_token_expire_days),
        }
    )


def decode_token(token: str) -> dict[str, Any]:
    """Decode a JWT and require the claims used by the auth contracts."""
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.algorithm],
            options={"require": ["exp", "sub", "jti", "type"]},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    for claim in ("sub", "jti", "type"):
        if not isinstance(payload.get(claim), str) or not payload[claim]:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
    if isinstance(payload["exp"], bool) or not isinstance(payload["exp"], (int, float)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def get_token_ttl_seconds(payload: dict[str, Any]) -> int:
    """Return remaining token lifetime, rounded up for revocation storage."""
    exp = payload.get("exp")
    if exp is None:
        return 0
    try:
        expires_at = datetime.fromtimestamp(float(exp), tz=UTC)
    except (TypeError, ValueError, OSError, OverflowError):
        return 0

    remaining = (expires_at - datetime.now(UTC)).total_seconds()
    return max(math.ceil(remaining), 0)


def verify_token_type(token: str, expected_type: str) -> dict[str, Any]:
    """Decode a token and enforce its access/refresh type."""
    payload = decode_token(token)
    if payload["type"] != expected_type:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token type. Expected {expected_type}",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload
