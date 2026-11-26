"""Shared JWT revocation helpers backed by the Redis cache."""

from app.services.cache_service import get_cache_service

BLACKLIST_PREFIX = "token_blacklist:"


def blacklist_key(token_id: str) -> str:
    """Return the cache key used to mark a token id as revoked."""
    return f"{BLACKLIST_PREFIX}{token_id}"


async def is_token_blacklisted(token_id: str | None) -> bool:
    """Check revocation strictly; Redis failures propagate as 503 errors."""
    if not token_id:
        return False
    cache = await get_cache_service()
    return await cache.exists(blacklist_key(token_id))


async def claim_token(token_id: str | None, ttl_seconds: int) -> bool:
    """Atomically claim a token id, returning False if it was already used."""
    if not token_id or ttl_seconds <= 0:
        return False
    cache = await get_cache_service()
    return await cache.set_if_absent(
        blacklist_key(token_id),
        {"revoked": True},
        expire=ttl_seconds,
    )


async def blacklist_token(
    token_id: str | None,
    ttl_seconds: int,
    **extra: object,
) -> bool:
    """Ensure a token is revoked and return whether revocation is stored."""
    if not token_id or ttl_seconds <= 0:
        return False
    cache = await get_cache_service()
    stored = await cache.set_if_absent(
        blacklist_key(token_id),
        {"revoked": True, **extra},
        expire=ttl_seconds,
    )
    if stored:
        return True
    # A concurrent or previous logout may already have stored the revocation.
    return await cache.exists(blacklist_key(token_id))
