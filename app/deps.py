"""Dependency injection for FastAPI."""

from datetime import UTC, datetime
from typing import Annotated, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_api_key, oauth2_scheme, verify_token_type
from app.core.token_blacklist import is_token_blacklisted
from app.schemas.database import APIKey, User, get_db

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _unauthorized(detail: str = "Could not validate credentials") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _user_from_api_key(raw_key: str, db: AsyncSession) -> User:
    if not raw_key.startswith("lexora_"):
        raise _unauthorized("Invalid API key")

    result = await db.execute(
        select(APIKey, User)
        .join(User, User.id == APIKey.user_id)
        .where(APIKey.key_hash == hash_api_key(raw_key))
    )
    pair = result.one_or_none()
    if pair is None:
        raise _unauthorized("Invalid API key")

    api_key, user = pair
    if api_key.expires_at is not None and _as_utc(api_key.expires_at) <= datetime.now(UTC):
        raise _unauthorized("API key has expired")
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled",
        )

    api_key.last_used_at = datetime.now(UTC)
    return user


async def get_current_user(
    db: Annotated[AsyncSession, Depends(get_db)],
    token: Annotated[Optional[str], Depends(oauth2_scheme)] = None,
    api_key: Annotated[Optional[str], Depends(api_key_header)] = None,
) -> User:
    """Authenticate with either a Bearer access JWT or an X-API-Key header."""
    if token:
        payload = verify_token_type(token, "access")
        if await is_token_blacklisted(payload["jti"]):
            raise _unauthorized("Token has been revoked")

        result = await db.execute(select(User).where(User.id == payload["sub"]))
        user = result.scalar_one_or_none()
        if user is None:
            raise _unauthorized("User not found")
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is disabled",
            )
        return user

    if api_key:
        return await _user_from_api_key(api_key, db)

    raise _unauthorized()


async def get_current_active_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Get the current active user."""
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled",
        )
    return current_user


async def get_optional_current_user(
    db: Annotated[AsyncSession, Depends(get_db)],
    token: Annotated[Optional[str], Depends(oauth2_scheme)] = None,
    api_key: Annotated[Optional[str], Depends(api_key_header)] = None,
) -> Optional[User]:
    """Return an authenticated user, or None when credentials are absent/invalid."""
    if not token and not api_key:
        return None
    try:
        return await get_current_user(token=token, db=db, api_key=api_key)
    except HTTPException:
        return None


def require_admin(current_user: Annotated[User, Depends(get_current_user)]) -> User:
    """Require admin privileges."""
    if not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required",
        )
    return current_user


DBSession = Annotated[AsyncSession, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]
ActiveUser = Annotated[User, Depends(get_current_active_user)]
