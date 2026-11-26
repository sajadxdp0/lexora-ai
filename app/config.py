"""Validated application configuration."""

from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed settings with production safety checks."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Lexora AI"
    app_version: str = "1.1.0"
    debug: bool = False
    environment: Literal["development", "testing", "staging", "production"] = "development"

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/lexora"
    database_pool_size: int = Field(default=20, ge=1)
    database_max_overflow: int = Field(default=10, ge=0)
    database_echo: bool = False

    redis_url: str = "redis://localhost:6379/0"

    secret_key: str = Field(default="", min_length=32)
    algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_expire_minutes: int = Field(default=30, ge=1)
    refresh_token_expire_days: int = Field(default=7, ge=1)

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimensions: int = Field(default=1536, ge=1)
    openai_max_tokens: int = Field(default=2000, ge=1)
    openai_temperature: float = Field(default=0.2, ge=0, le=2)
    openai_request_timeout_seconds: float = Field(default=60.0, gt=0)
    openai_max_retries: int = Field(default=2, ge=0, le=5)

    upload_dir: str = "./uploads"
    max_file_size: int = Field(default=50 * 1024 * 1024, ge=1)
    allowed_extensions: list[str] = ["pdf", "txt", "md", "docx"]
    max_pdf_pages: int = Field(default=500, ge=1)
    max_extracted_characters: int = Field(default=2_000_000, ge=1)
    max_docx_uncompressed_bytes: int = Field(default=100 * 1024 * 1024, ge=1)
    document_processing_mode: Literal["inline", "background"] = "inline"

    faiss_index_path: str = "./data/faiss"
    embedding_batch_size: int = Field(default=100, ge=1)
    retrieval_cache_ttl_seconds: int = Field(default=3600, ge=0)

    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"

    rate_limit_per_minute: int = Field(default=60, ge=1)
    trusted_proxy_ips: list[str] = ["127.0.0.1", "::1"]
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:8000"]

    @field_validator("allowed_extensions", "cors_origins", "trusted_proxy_ips", mode="before")
    @classmethod
    def parse_list_settings(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("allowed_extensions")
    @classmethod
    def normalize_extensions(cls, value: list[str]) -> list[str]:
        normalized = [item.lower().lstrip(".") for item in value]
        unsupported = set(normalized) - {"pdf", "txt", "md", "docx"}
        if unsupported:
            raise ValueError(f"Unsupported document extensions: {sorted(unsupported)}")
        return list(dict.fromkeys(normalized))

    @field_validator("document_processing_mode", mode="before")
    @classmethod
    def normalize_processing_mode(cls, value: str) -> str:
        return value.lower().strip()

    @model_validator(mode="after")
    def validate_production(self) -> "Settings":
        if not self.is_production:
            return self

        placeholders = {
            "change-me-in-production-min-32-characters",
            "your-super-secret-key-change-in-production-min-32-chars",
        }
        if self.secret_key in placeholders or len(self.secret_key) < 32:
            raise ValueError("SECRET_KEY must be a unique high-entropy value")
        if not self.openai_api_key or self.openai_api_key.startswith("your-"):
            raise ValueError("OPENAI_API_KEY is required in production")
        if "*" in self.cors_origins:
            raise ValueError("CORS_ORIGINS cannot contain '*' in production")
        redis = urlsplit(self.redis_url)
        if not redis.password or redis.hostname in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("REDIS_URL must use an authenticated remote Redis service")
        if "postgres:postgres@" in self.database_url:
            raise ValueError("DATABASE_URL must not use the development credentials")
        return self

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        return self.environment == "development"

    @property
    def is_testing(self) -> bool:
        return self.environment == "testing"

    @property
    def database_sync_url(self) -> str:
        return self.database_url.replace("postgresql+asyncpg", "postgresql+psycopg2")


@lru_cache
def get_settings() -> Settings:
    return Settings()
