"""API key management endpoints."""

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Response, status
from sqlalchemy import select

from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.core.security import generate_api_key, hash_api_key
from app.deps import CurrentUser, DBSession
from app.models.user import APIKeyCreate, APIKeyCreated, APIKeyResponse
from app.schemas.database import APIKey

logger = get_logger(__name__)
router = APIRouter()


@router.post("", response_model=APIKeyCreated, status_code=status.HTTP_201_CREATED)
async def create_api_key(
    key_data: APIKeyCreate,
    current_user: CurrentUser,
    db: DBSession,
) -> dict:
    """Create an API key and return its raw value exactly once."""
    raw_key = generate_api_key()
    expires_at = None
    if key_data.expires_in_days is not None:
        expires_at = datetime.now(UTC) + timedelta(days=key_data.expires_in_days)

    api_key = APIKey(
        user_id=current_user.id,
        key_hash=hash_api_key(raw_key),
        name=key_data.name,
        expires_at=expires_at,
    )
    db.add(api_key)
    await db.commit()
    await db.refresh(api_key)

    logger.info("api_key_created", user_id=current_user.id, api_key_id=api_key.id)
    return {
        "id": api_key.id,
        "name": api_key.name,
        "last_used_at": api_key.last_used_at,
        "key": raw_key,
        "created_at": api_key.created_at,
        "expires_at": api_key.expires_at,
    }


@router.get("", response_model=list[APIKeyResponse])
async def list_api_keys(current_user: CurrentUser, db: DBSession) -> list[APIKey]:
    """List key metadata without hashes or raw key values."""
    result = await db.execute(
        select(APIKey).where(APIKey.user_id == current_user.id).order_by(APIKey.created_at.desc())
    )
    return list(result.scalars().all())


@router.delete("/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_api_key(key_id: str, current_user: CurrentUser, db: DBSession) -> Response:
    """Delete an API key owned by the current user."""
    result = await db.execute(
        select(APIKey).where(APIKey.id == key_id, APIKey.user_id == current_user.id)
    )
    api_key = result.scalar_one_or_none()
    if api_key is None:
        raise NotFoundError("API key not found")

    await db.delete(api_key)
    await db.commit()
    logger.info("api_key_deleted", user_id=current_user.id, api_key_id=key_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
