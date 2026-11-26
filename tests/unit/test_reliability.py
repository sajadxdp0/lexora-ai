"""Rate limiting, Redis primitives, and fail-closed revocation tests."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.core import rate_limit
from app.core.exceptions import ServiceUnavailableError
from app.core.token_blacklist import is_token_blacklisted
from app.services import cache_service as cache_module
from app.services.cache_service import CacheService


class WindowCache:
    def __init__(self) -> None:
        self.windows: dict[str, tuple[int, float]] = {}
        self.lock = asyncio.Lock()
        self.now = time.time()
        self.fail = False

    async def increment_window(self, key: str, window_seconds: int = 60) -> tuple[int, int]:
        if self.fail:
            raise ServiceUnavailableError("down")
        async with self.lock:
            count, expires_at = self.windows.get(key, (0, self.now + window_seconds))
            if expires_at <= self.now:
                count, expires_at = 0, self.now + window_seconds
            count += 1
            self.windows[key] = (count, expires_at)
            return count, max(1, int(expires_at - self.now + 0.999))


def _install_cache(monkeypatch, cache: WindowCache) -> None:
    async def get_cache():
        return cache

    monkeypatch.setattr(rate_limit, "get_cache_service", get_cache)


def _limited_app(limit: int) -> FastAPI:
    app = FastAPI()

    @app.middleware("http")
    async def limiter(request, call_next):
        return await rate_limit.rate_limit_middleware(request, call_next, limit)

    @app.get("/api/v1/documents/{document_id}")
    async def documents(document_id: str):
        return JSONResponse({"id": document_id})

    @app.get("/api/v1/chat")
    async def chat():
        return JSONResponse({"ok": True})

    @app.get("/health")
    async def health():
        return JSONResponse({"ok": True})

    return app


def test_fixed_window_is_shared_across_app_instances(monkeypatch):
    cache = WindowCache()
    _install_cache(monkeypatch, cache)
    first = TestClient(_limited_app(2))
    second = TestClient(_limited_app(2))

    assert first.get("/api/v1/documents/1").status_code == 200
    assert second.get("/api/v1/documents/2").status_code == 200
    response = first.get("/api/v1/documents/3")
    assert response.status_code == 429
    assert 0 < int(response.headers["Retry-After"]) <= 60
    assert response.json()["error"]["code"] == "RateLimited"

    cache.now += 61
    assert second.get("/api/v1/documents/3").status_code == 200


def test_rate_limit_uses_route_categories(monkeypatch):
    cache = WindowCache()
    _install_cache(monkeypatch, cache)
    client = TestClient(_limited_app(1))

    assert client.get("/api/v1/documents/1").status_code == 200
    assert client.get("/api/v1/documents/999").status_code == 429
    assert client.get("/api/v1/chat").status_code == 200


def test_untrusted_forwarded_for_cannot_bypass_limit(monkeypatch):
    cache = WindowCache()
    _install_cache(monkeypatch, cache)
    monkeypatch.setattr(rate_limit.settings, "trusted_proxy_ips", [])
    client = TestClient(_limited_app(1))

    assert (
        client.get("/api/v1/documents/1", headers={"X-Forwarded-For": "198.51.100.1"}).status_code
        == 200
    )
    assert (
        client.get("/api/v1/documents/2", headers={"X-Forwarded-For": "198.51.100.2"}).status_code
        == 429
    )


def test_trusted_proxy_uses_nearest_untrusted_forwarded_address(monkeypatch):
    monkeypatch.setattr(rate_limit.settings, "trusted_proxy_ips", ["10.0.0.2"])
    request = SimpleNamespace(
        client=SimpleNamespace(host="10.0.0.2"),
        headers={"X-Forwarded-For": "spoofed, 198.51.100.7, 10.0.0.2"},
    )
    assert rate_limit._client_key(request) == "198.51.100.7"


def test_non_api_paths_do_not_consume_limit(monkeypatch):
    cache = WindowCache()
    _install_cache(monkeypatch, cache)
    client = TestClient(_limited_app(1))

    for _ in range(5):
        assert client.get("/health").status_code == 200
    assert cache.windows == {}
    assert client.get("/api/v1/chat").status_code == 200


def test_limiter_fails_closed_when_redis_is_unavailable(monkeypatch):
    cache = WindowCache()
    cache.fail = True
    _install_cache(monkeypatch, cache)
    response = TestClient(_limited_app(10)).get("/api/v1/chat")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "ServiceUnavailableError"


class FailingRedis:
    async def ping(self):
        raise ConnectionError("down")

    async def aclose(self):
        pass

    async def exists(self, key):
        raise ConnectionError("down")

    async def get(self, key):
        raise ConnectionError("down")

    async def set(self, *args, **kwargs):
        raise ConnectionError("down")


@pytest.mark.asyncio
async def test_cache_connect_and_exists_fail_closed(monkeypatch):
    service = CacheService()
    monkeypatch.setattr(cache_module.redis, "from_url", lambda *a, **k: FailingRedis())

    with pytest.raises(ServiceUnavailableError):
        await service.connect()
    assert service.redis is None

    service.redis = FailingRedis()
    with pytest.raises(ServiceUnavailableError):
        await service.exists("token_blacklist:test")
    with pytest.raises(ServiceUnavailableError):
        await service.set_if_absent("claim", {"revoked": True}, 60)
    with pytest.raises(ServiceUnavailableError):
        await service.increment_window("window", 60)
    assert await service.get("missing") is None
    assert await service.set("key", {"value": 1}) is False
    assert await service.flush_pattern("*") == 0


class AtomicRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.expires: dict[str, float] = {}
        self.lock = asyncio.Lock()

    async def set(self, key, value, nx=False, ex=None):
        async with self.lock:
            if nx and key in self.values and self.expires.get(key, float("inf")) > time.time():
                return None
            self.values[key] = value
            if ex is not None:
                self.expires[key] = time.time() + ex
            return True

    async def eval(self, script, key_count, key, window_seconds):
        async with self.lock:
            count = int(self.values.get(key, "0")) + 1
            self.values[key] = str(count)
            if count == 1:
                self.expires[key] = time.time() + window_seconds
            return count, max(1, int(self.expires[key] - time.time() + 0.999))


@pytest.mark.asyncio
async def test_strict_cache_primitives_are_atomic():
    service = CacheService()
    service.redis = AtomicRedis()

    claims = await asyncio.gather(
        *(service.set_if_absent("claim", {"revoked": True}, 60) for _ in range(10))
    )
    assert claims.count(True) == 1
    assert claims.count(False) == 9

    counts = await asyncio.gather(*(service.increment_window("window", 60) for _ in range(20)))
    assert sorted(count for count, _ in counts) == list(range(1, 21))
    assert all(0 < ttl <= 60 for _, ttl in counts)


@pytest.mark.asyncio
async def test_blacklist_lookup_does_not_fail_open(monkeypatch):
    class UnavailableCache:
        async def exists(self, key):
            raise ServiceUnavailableError("down")

    async def get_cache():
        return UnavailableCache()

    monkeypatch.setattr("app.core.token_blacklist.get_cache_service", get_cache)
    with pytest.raises(ServiceUnavailableError):
        await is_token_blacklisted("some-jti")
