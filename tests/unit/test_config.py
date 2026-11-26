"""Security-sensitive configuration validation."""

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_secret_key_is_required_and_long_enough(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, secret_key="short")
    monkeypatch.delenv("SECRET_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_production_accepts_hardened_configuration():
    settings = Settings(
        _env_file=None,
        environment="production",
        secret_key="unique-production-secret-with-at-least-32-characters",
        openai_api_key="sk-test",
        database_url="postgresql+asyncpg://lexora:strong-password@db.example/lexora",
        redis_url="redis://:strong-password@redis.example:6379/0",
        cors_origins=["https://app.example"],
    )
    assert settings.is_production
    assert settings.database_sync_url.startswith("postgresql+psycopg2://")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"secret_key": "change-me-in-production-min-32-characters"}, "SECRET_KEY"),
        ({"openai_api_key": ""}, "OPENAI_API_KEY"),
        ({"cors_origins": ["*"]}, "CORS_ORIGINS"),
        ({"redis_url": "redis://localhost:6379/0"}, "REDIS_URL"),
        (
            {"database_url": "postgresql+asyncpg://postgres:postgres@db.example/lexora"},
            "DATABASE_URL",
        ),
    ],
)
def test_production_rejects_insecure_defaults(overrides: dict, message: str):
    values = {
        "environment": "production",
        "secret_key": "unique-production-secret-with-at-least-32-characters",
        "openai_api_key": "sk-test",
        "database_url": "postgresql+asyncpg://lexora:strong-password@db.example/lexora",
        "redis_url": "redis://:strong-password@redis.example:6379/0",
        "cors_origins": ["https://app.example"],
        "_env_file": None,
    }
    values.update(overrides)
    with pytest.raises(ValidationError, match=message):
        Settings(**values)


def test_comma_separated_settings_are_normalized():
    settings = Settings(
        _env_file=None,
        secret_key="development-secret-with-at-least-32-characters",
        allowed_extensions=".PDF, txt,md",
        cors_origins="http://localhost:3000, http://localhost:8000",
        trusted_proxy_ips="10.0.0.1,10.0.0.2",
    )
    assert settings.allowed_extensions == ["pdf", "txt", "md"]
    assert settings.cors_origins == ["http://localhost:3000", "http://localhost:8000"]
    assert settings.trusted_proxy_ips == ["10.0.0.1", "10.0.0.2"]
