"""Cache service using Redis."""

import json
from typing import Any, Optional

import redis.asyncio as redis

from app.config import get_settings
from app.core.exceptions import ServiceUnavailableError
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)

_INCREMENT_WINDOW_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
local ttl = redis.call('TTL', KEYS[1])
return {count, ttl}
"""


class CacheService:
    """Redis cache with soft retrieval and strict revocation primitives."""

    def __init__(self) -> None:
        self.redis: Optional[redis.Redis] = None

    async def connect(self) -> None:
        """Connect to Redis, raising when the service is unavailable."""
        if self.redis is not None:
            return
        client = None
        try:
            client = redis.from_url(
                settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
            )
            await client.ping()
        except Exception as exc:
            self.redis = None
            if client is not None:
                try:
                    await client.aclose()
                except Exception:
                    pass
            logger.warning("redis_connection_failed", error=str(exc))
            raise ServiceUnavailableError("Redis is unavailable") from exc
        self.redis = client
        logger.info("redis_connected")

    async def disconnect(self) -> None:
        """Close the Redis connection."""
        if self.redis is not None:
            await self.redis.aclose()
            self.redis = None
            logger.info("redis_disconnected")

    async def _ensure_connected(self) -> redis.Redis:
        if self.redis is None:
            await self.connect()
        assert self.redis is not None
        return self.redis

    async def get(self, key: str) -> Optional[dict]:
        """Retrieve a cached JSON value; cache failures are non-fatal."""
        try:
            client = await self._ensure_connected()
            value = await client.get(key)
            if not value:
                return None
            loaded = json.loads(value)
            return loaded if isinstance(loaded, dict) else None
        except Exception as exc:
            logger.warning("cache_get_error", key=key, error=str(exc))
            return None

    async def set(self, key: str, value: Any, expire: Optional[int] = None) -> bool:
        """Store a JSON value; report cache write failures without raising."""
        try:
            client = await self._ensure_connected()
            serialized = json.dumps(value)
            if expire:
                await client.setex(key, expire, serialized)
            else:
                await client.set(key, serialized)
            return True
        except Exception as exc:
            logger.warning("cache_set_error", key=key, error=str(exc))
            return False

    async def set_if_absent(self, key: str, value: Any, expire: int) -> bool:
        """Atomically store a value only if absent, raising on Redis failure."""
        client = await self._ensure_connected()
        try:
            result = await client.set(key, json.dumps(value), nx=True, ex=expire)
            return result is True
        except Exception as exc:
            logger.warning("cache_set_if_absent_error", key=key, error=str(exc))
            raise ServiceUnavailableError("Redis is unavailable") from exc

    async def delete(self, key: str) -> bool:
        """Delete a cached value; cache failures are non-fatal."""
        try:
            client = await self._ensure_connected()
            await client.delete(key)
            return True
        except Exception as exc:
            logger.warning("cache_delete_error", key=key, error=str(exc))
            return False

    async def exists(self, key: str) -> bool:
        """Check existence strictly so revocation fails closed."""
        client = await self._ensure_connected()
        try:
            return await client.exists(key) > 0
        except Exception as exc:
            logger.warning("cache_exists_error", key=key, error=str(exc))
            raise ServiceUnavailableError("Redis is unavailable") from exc

    async def increment(self, key: str, amount: int = 1) -> Optional[int]:
        """Increment a soft cache counter."""
        try:
            client = await self._ensure_connected()
            return int(await client.incrby(key, amount))
        except Exception as exc:
            logger.warning("cache_increment_error", key=key, error=str(exc))
            return None

    async def increment_window(self, key: str, window_seconds: int = 60) -> tuple[int, int]:
        """Atomically increment a fixed-window counter and return count/TTL."""
        client = await self._ensure_connected()
        try:
            count, ttl = await client.eval(
                _INCREMENT_WINDOW_SCRIPT,
                1,
                key,
                window_seconds,
            )
            return int(count), max(int(ttl), 1)
        except Exception as exc:
            logger.warning("cache_increment_window_error", key=key, error=str(exc))
            raise ServiceUnavailableError("Redis is unavailable") from exc

    async def expire(self, key: str, seconds: int) -> bool:
        """Set a key TTL; cache failures are non-fatal."""
        try:
            client = await self._ensure_connected()
            return bool(await client.expire(key, seconds))
        except Exception as exc:
            logger.warning("cache_expire_error", key=key, error=str(exc))
            return False

    async def flush_pattern(self, pattern: str) -> int:
        """Delete matching cache keys; failures are non-fatal."""
        try:
            client = await self._ensure_connected()
            keys = [key async for key in client.scan_iter(match=pattern)]
            return int(await client.delete(*keys)) if keys else 0
        except Exception as exc:
            logger.warning("cache_flush_error", pattern=pattern, error=str(exc))
            return 0


cache_service = CacheService()


async def get_cache_service() -> CacheService:
    """Return the shared cache after ensuring Redis is reachable."""
    await cache_service.connect()
    return cache_service
