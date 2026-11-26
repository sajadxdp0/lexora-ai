"""Redis-backed fixed-window rate limiting for /api/v1."""

from __future__ import annotations

from ipaddress import ip_address
from typing import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.core.exceptions import ServiceUnavailableError
from app.core.logging import get_logger
from app.services.cache_service import CacheService, get_cache_service

settings = get_settings()
logger = get_logger(__name__)
WINDOW_SECONDS = 60
_ROUTE_CATEGORIES = frozenset({"auth", "api-keys", "documents", "chat"})


def _trusted_proxy(host: str) -> bool:
    try:
        address = ip_address(host)
    except ValueError:
        return False
    for trusted in settings.trusted_proxy_ips:
        try:
            if address == ip_address(trusted):
                return True
        except ValueError:
            continue
    return False


def _client_key(request: Request) -> str:
    """Use forwarding headers only behind an explicitly trusted immediate peer."""
    peer = request.client.host if request.client else "unknown"
    if not _trusted_proxy(peer):
        return peer

    forwarded = request.headers.get("X-Forwarded-For", "")
    addresses = [part.strip() for part in forwarded.split(",") if part.strip()]
    # Walk from the immediate peer outward, skipping trusted proxy hops. This
    # prevents a client from spoofing the leftmost X-Forwarded-For entry.
    for host in reversed(addresses):
        try:
            ip_address(host)
        except ValueError:
            continue
        if not _trusted_proxy(host):
            return host
    return addresses[0] if addresses else peer


def _route_category(path: str) -> str:
    parts = path.strip("/").split("/")
    if len(parts) >= 3 and parts[:2] == ["api", "v1"]:
        category = parts[2]
        return category if category in _ROUTE_CATEGORIES else "other"
    return "root"


async def rate_limit_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
    limit_per_minute: int,
) -> Response:
    """Rate-limit API requests by client and route category using Redis."""
    if not request.url.path.startswith("/api/v1"):
        return await call_next(request)

    category = _route_category(request.url.path)
    try:
        cache: CacheService = await get_cache_service()
        key = f"rate_limit:{_client_key(request)}:{category}"
        count, ttl = await cache.increment_window(key, WINDOW_SECONDS)
    except ServiceUnavailableError:
        logger.warning("rate_limit_unavailable", category=category)
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "ServiceUnavailableError",
                    "message": "Rate limiting service is unavailable",
                }
            },
        )

    if count > limit_per_minute:
        return JSONResponse(
            status_code=429,
            content={"error": {"code": "RateLimited", "message": "Rate limit exceeded"}},
            headers={"Retry-After": str(ttl)},
        )
    return await call_next(request)
