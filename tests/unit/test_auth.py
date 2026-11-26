"""Unit tests for authentication and refresh-token security contracts."""

import asyncio
from datetime import UTC, datetime, timedelta

import jwt
import pytest
import pytest_asyncio
from fastapi import HTTPException
from httpx import AsyncClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core import rate_limit, token_blacklist
from app.core.exceptions import ServiceUnavailableError
from app.core.security import (
    PasswordTooLongError,
    create_access_token,
    create_refresh_token,
    decode_token,
    get_password_hash,
    get_token_ttl_seconds,
    verify_password,
    verify_token_type,
)
from app.main import app
from app.schemas.database import get_db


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


@pytest.mark.asyncio
async def test_register_success(client: AsyncClient):
    response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "newuser@example.com",
            "password": "password123",
            "full_name": "New User",
        },
    )

    assert response.status_code == 201
    data = response.json()
    assert data["email"] == "newuser@example.com"
    assert data["full_name"] == "New User"
    assert "id" in data
    assert "password_hash" not in data


@pytest.mark.asyncio
async def test_register_normalizes_email_and_login_is_case_insensitive(client: AsyncClient):
    registered = await client.post(
        "/api/v1/auth/register",
        json={"email": "  Mixed.Case@Example.COM ", "password": "password123"},
    )
    assert registered.status_code == 201
    assert registered.json()["email"] == "mixed.case@example.com"

    login = await client.post(
        "/api/v1/auth/login",
        data={"username": "MIXED.CASE@example.com", "password": "password123"},
    )
    assert login.status_code == 200


@pytest.mark.asyncio
async def test_register_duplicate_email(client: AsyncClient, test_user):
    response = await client.post(
        "/api/v1/auth/register",
        json={"email": "TEST@example.com", "password": "password123"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["message"] == "Email already registered"


@pytest.mark.asyncio
async def test_register_translates_integrity_error(client: AsyncClient, db_session, monkeypatch):
    async def duplicate_commit():
        raise IntegrityError("duplicate", {}, Exception("unique violation"))

    monkeypatch.setattr(db_session, "commit", duplicate_commit)
    response = await client.post(
        "/api/v1/auth/register",
        json={"email": "race@example.com", "password": "password123"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["message"] == "Email already registered"


@pytest.mark.asyncio
async def test_register_rejects_password_over_bcrypt_byte_limit(client: AsyncClient):
    response = await client.post(
        "/api/v1/auth/register",
        json={"email": "long@example.com", "password": "é" * 73},
    )
    assert response.status_code == 422
    detail = response.json()["error"]["details"][0]
    assert detail["type"] == "string_too_long"
    assert detail["ctx"]["max_length"] == 72


def test_password_helpers_reject_overlong_input_without_truncation():
    hashed = get_password_hash("a" * 72)
    assert verify_password("a" * 72, hashed)
    assert not verify_password("a" * 73, hashed)
    with pytest.raises(PasswordTooLongError):
        get_password_hash("a" * 73)


@pytest.mark.asyncio
async def test_login_success(client: AsyncClient, test_user):
    response = await client.post(
        "/api/v1/auth/login",
        data={"username": "test@example.com", "password": "password123"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert "refresh_token" in data
    assert data["token_type"] == "bearer"


@pytest.mark.asyncio
async def test_login_invalid_password(client: AsyncClient, test_user):
    response = await client.post(
        "/api/v1/auth/login",
        data={"username": "test@example.com", "password": "wrongpassword"},
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_login_invalid_email(client: AsyncClient):
    response = await client.post(
        "/api/v1/auth/login",
        data={"username": "nonexistent@example.com", "password": "password123"},
    )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_get_current_user(client: AsyncClient, auth_headers):
    response = await client.get("/api/v1/auth/me", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["email"] == "test@example.com"


@pytest.mark.asyncio
async def test_get_current_user_unauthorized(client: AsyncClient):
    assert (await client.get("/api/v1/auth/me")).status_code == 401


def test_access_token_reserved_claims_cannot_be_overridden():
    token = create_access_token(
        "real-user",
        additional_claims={
            "sub": "attacker",
            "type": "refresh",
            "jti": "attacker-jti",
            "exp": 0,
            "nbf": datetime.now(UTC) + timedelta(days=1),
            "aud": "untrusted-audience",
            "role": "reader",
        },
    )
    payload = decode_token(token)
    assert payload["sub"] == "real-user"
    assert payload["type"] == "access"
    assert payload["jti"] != "attacker-jti"
    assert payload["exp"] > 0
    assert payload["role"] == "reader"


def test_token_ttl_reports_remaining_lifetime_and_zero_when_expired():
    ttl = get_token_ttl_seconds({"exp": (datetime.now(UTC) + timedelta(seconds=60)).timestamp()})
    assert 59 <= ttl <= 60
    assert (
        get_token_ttl_seconds({"exp": (datetime.now(UTC) - timedelta(seconds=1)).timestamp()}) == 0
    )


def test_expired_access_token_is_rejected():
    token = create_access_token("user-id", expires_delta=timedelta(seconds=-1))
    with pytest.raises(HTTPException) as error:
        decode_token(token)
    assert error.value.status_code == 401


@pytest.mark.parametrize("missing_claim", ["exp", "sub", "jti", "type"])
def test_decode_requires_security_claims(missing_claim):
    payload = {
        "sub": "user-id",
        "type": "access",
        "jti": "token-id",
        "exp": datetime.now(UTC) + timedelta(minutes=5),
    }
    del payload[missing_claim]
    token = jwt.encode(payload, "test-secret-key-for-testing-only-32characters", algorithm="HS256")
    with pytest.raises(HTTPException) as error:
        decode_token(token)
    assert error.value.status_code == 401


def test_refresh_token_cannot_be_used_as_access_token():
    with pytest.raises(HTTPException) as error:
        verify_token_type(create_refresh_token("user-id"), "access")
    assert error.value.status_code == 401


@pytest.mark.asyncio
async def test_refresh_requires_json_body(client: AsyncClient, test_user):
    token = create_refresh_token(test_user.id)
    response = await client.post("/api/v1/auth/refresh", params={"refresh_token": token})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_refresh_rotates_and_replay_is_rejected(client: AsyncClient, test_user):
    old_refresh = create_refresh_token(test_user.id)
    first = await client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh})
    assert first.status_code == 200
    new_refresh = first.json()["refresh_token"]
    assert new_refresh != old_refresh
    assert decode_token(new_refresh)["jti"] != decode_token(old_refresh)["jti"]

    replay = await client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh})
    assert replay.status_code == 401

    second = await client.post("/api/v1/auth/refresh", json={"refresh_token": new_refresh})
    assert second.status_code == 200


@pytest.mark.asyncio
async def test_concurrent_refresh_issues_exactly_one_replacement(
    client: AsyncClient, test_user, db_session
):
    old_refresh = create_refresh_token(test_user.id)
    session_factory = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as session:
            yield session

    previous_override = app.dependency_overrides[get_db]
    app.dependency_overrides[get_db] = override_get_db
    try:
        responses = await asyncio.gather(
            *(
                client.post("/api/v1/auth/refresh", json={"refresh_token": old_refresh})
                for _ in range(8)
            )
        )
    finally:
        app.dependency_overrides[get_db] = previous_override

    statuses = [response.status_code for response in responses]
    assert statuses.count(200) == 1
    assert statuses.count(401) == 7


@pytest.mark.asyncio
async def test_logout_revokes_access_token(client: AsyncClient, auth_headers):
    logout = await client.post("/api/v1/auth/logout", headers=auth_headers)
    assert logout.status_code == 200
    assert (await client.get("/api/v1/auth/me", headers=auth_headers)).status_code == 401


@pytest.mark.asyncio
async def test_logout_and_refresh_fail_closed_without_burning_token(
    client: AsyncClient, auth_headers, memory_cache, monkeypatch
):
    async def unavailable(*args, **kwargs):
        raise ServiceUnavailableError("down")

    original_set_if_absent = memory_cache.set_if_absent
    monkeypatch.setattr(memory_cache, "set_if_absent", unavailable)
    assert (await client.post("/api/v1/auth/logout", headers=auth_headers)).status_code == 503
    assert (await client.get("/api/v1/auth/me", headers=auth_headers)).status_code == 200

    refresh = create_refresh_token("test-user-id")
    failed_refresh = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh})
    assert failed_refresh.status_code == 503
    monkeypatch.setattr(memory_cache, "set_if_absent", original_set_if_absent)
    successful_refresh = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh})
    assert successful_refresh.status_code == 200
