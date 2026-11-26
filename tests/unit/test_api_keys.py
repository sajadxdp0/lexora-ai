"""API key lifecycle and authentication tests."""

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy import select

from app.core import rate_limit, token_blacklist
from app.core.security import get_password_hash
from app.schemas.database import APIKey, User


class MemoryCache:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}
        self.lock = asyncio.Lock()

    async def exists(self, key: str) -> bool:
        return key in self.values

    async def set_if_absent(self, key: str, value: object, expire: int) -> bool:
        async with self.lock:
            if key in self.values:
                return False
            self.values[key] = value
            return True

    async def increment_window(self, key: str, window_seconds: int = 60) -> tuple[int, int]:
        return 1, window_seconds


@pytest_asyncio.fixture(autouse=True)
async def memory_cache(monkeypatch):
    cache = MemoryCache()

    async def get_cache():
        return cache

    monkeypatch.setattr(token_blacklist, "get_cache_service", get_cache)
    monkeypatch.setattr(rate_limit, "get_cache_service", get_cache)
    return cache


async def _create_key(client: AsyncClient, headers: dict[str, str], **payload):
    return await client.post("/api/v1/api-keys", headers=headers, json=payload)


@pytest.mark.asyncio
async def test_api_key_create_list_auth_and_delete(client: AsyncClient, auth_headers, db_session):
    created = await _create_key(client, auth_headers, name="deployment", expires_in_days=30)
    assert created.status_code == 201
    data = created.json()
    raw_key = data["key"]
    assert raw_key.startswith("lexora_")
    assert data["name"] == "deployment"
    assert data["expires_at"] is not None

    result = await db_session.execute(select(APIKey).where(APIKey.id == data["id"]))
    api_key = result.scalar_one()
    assert api_key.key_hash == hashlib.sha256(raw_key.encode()).hexdigest()
    assert api_key.key_hash != raw_key
    assert api_key.last_used_at is None

    authenticated = await client.get("/api/v1/auth/me", headers={"X-API-Key": raw_key})
    assert authenticated.status_code == 200
    assert authenticated.json()["email"] == "test@example.com"
    await db_session.refresh(api_key)
    assert api_key.last_used_at is not None

    listed = await client.get("/api/v1/api-keys", headers=auth_headers)
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    metadata = listed.json()[0]
    assert metadata["id"] == data["id"]
    assert "key" not in metadata
    assert "key_hash" not in metadata
    assert raw_key not in listed.text
    assert api_key.key_hash not in listed.text

    deleted = await client.delete(f"/api/v1/api-keys/{data['id']}", headers=auth_headers)
    assert deleted.status_code == 204
    assert (await client.get("/api/v1/auth/me", headers={"X-API-Key": raw_key})).status_code == 401


@pytest.mark.asyncio
async def test_api_key_routes_require_authentication(client: AsyncClient):
    assert (await client.get("/api/v1/api-keys")).status_code == 401
    assert (await _create_key(client, {}, name="unauthorized")).status_code == 401


@pytest.mark.asyncio
async def test_invalid_and_malformed_api_keys_are_rejected(client: AsyncClient, auth_headers):
    assert (
        await client.get("/api/v1/auth/me", headers={"X-API-Key": "not-a-lexora-key"})
    ).status_code == 401
    assert (
        await client.get("/api/v1/auth/me", headers={"X-API-Key": "lexora_invalid"})
    ).status_code == 401
    assert (await _create_key(client, auth_headers)).status_code == 201


@pytest.mark.asyncio
async def test_expired_api_key_is_rejected(
    client: AsyncClient, auth_headers, test_user, db_session
):
    expired = APIKey(
        user_id=test_user.id,
        key_hash=hashlib.sha256(b"lexora_expired").hexdigest(),
        name="expired",
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )
    db_session.add(expired)
    await db_session.commit()

    response = await client.get("/api/v1/auth/me", headers={"X-API-Key": "lexora_expired"})
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_api_key_cannot_logout_without_bearer_token(client: AsyncClient, auth_headers):
    created = await _create_key(client, auth_headers, name="programmatic")
    assert created.status_code == 201
    response = await client.post(
        "/api/v1/auth/logout", headers={"X-API-Key": created.json()["key"]}
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_api_key_rejects_disabled_user(
    client: AsyncClient, auth_headers, test_user, db_session
):
    created = await _create_key(client, auth_headers, name="disabled-user")
    assert created.status_code == 201
    test_user.is_active = False
    await db_session.commit()

    response = await client.get("/api/v1/auth/me", headers={"X-API-Key": created.json()["key"]})
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_api_key_delete_is_scoped_to_owner(client: AsyncClient, auth_headers, db_session):
    other_user = User(
        id="other-user-id",
        email="other@example.com",
        password_hash=get_password_hash("password123"),
    )
    other_key = APIKey(
        id="other-user-key",
        user_id=other_user.id,
        key_hash=hashlib.sha256(b"lexora_other").hexdigest(),
    )
    db_session.add(other_user)
    db_session.add(other_key)
    await db_session.commit()

    response = await client.delete("/api/v1/api-keys/other-user-key", headers=auth_headers)
    assert response.status_code == 404
    result = await db_session.execute(select(APIKey).where(APIKey.id == "other-user-key"))
    assert result.scalar_one() is not None


@pytest.mark.asyncio
async def test_logged_out_jwt_does_not_revoke_api_key(client: AsyncClient, auth_headers):
    created = await _create_key(client, auth_headers, name="independent")
    assert created.status_code == 201
    assert (await client.post("/api/v1/auth/logout", headers=auth_headers)).status_code == 200
    assert (await client.get("/api/v1/auth/me", headers=auth_headers)).status_code == 401
    assert (
        await client.get("/api/v1/auth/me", headers={"X-API-Key": created.json()["key"]})
    ).status_code == 200
