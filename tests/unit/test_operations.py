"""Operational endpoint and error-envelope contracts."""

from httpx import AsyncClient


async def test_health_reports_version(client: AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["version"] == "1.1.0"


async def test_ready_checks_database_and_cache(client: AsyncClient):
    response = await client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "database": "connected",
        "cache": "connected",
    }


async def test_request_id_is_returned(client: AsyncClient):
    response = await client.get("/health", headers={"X-Request-ID": "request-123"})
    assert response.headers["X-Request-ID"] == "request-123"


async def test_validation_errors_use_standard_envelope(client: AsyncClient):
    response = await client.post("/api/v1/auth/register", json={"email": "invalid"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "ValidationError"
    assert body["error"]["message"] == "Request validation failed"
