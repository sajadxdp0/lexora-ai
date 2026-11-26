"""FastAPI application entrypoint and operational endpoints."""

import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import Counter, Histogram, generate_latest
from sqlalchemy import text
from starlette.exceptions import HTTPException

from app.api.v1.router import api_router
from app.config import get_settings
from app.core.exceptions import LexoraException
from app.core.logging import configure_logging, get_logger
from app.core.rate_limit import rate_limit_middleware
from app.schemas.database import engine
from app.services.cache_service import cache_service

settings = get_settings()
configure_logging()
logger = get_logger(__name__)

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration",
    ["method", "endpoint"],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("application_starting", version=settings.app_version)
    try:
        await cache_service.connect()
    except Exception as exc:
        logger.warning("cache_connection_failed_at_startup", error=str(exc))
    logger.info("application_ready")
    yield
    try:
        await cache_service.disconnect()
    except Exception:
        pass
    logger.info("application_shutdown")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Private document question-answering API with grounded citations.",
    lifespan=lifespan,
    openapi_tags=[
        {"name": "auth", "description": "Registration, sessions, and API keys"},
        {"name": "documents", "description": "Document ingestion and lifecycle"},
        {"name": "chat", "description": "Grounded answers and conversation history"},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(LexoraException)
async def lexora_exception_handler(request: Request, exc: LexoraException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.__class__.__name__,
                "message": exc.message,
                "details": jsonable_encoder(exc.details),
            }
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": "HTTPError", "message": str(exc.detail)}},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "ValidationError",
                "message": "Request validation failed",
                "details": jsonable_encoder(exc.errors()),
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unhandled_request_error",
        request_id=request.headers.get("X-Request-ID"),
        error_type=type(exc).__name__,
        error=str(exc),
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "InternalServerError",
                "message": "An unexpected error occurred",
            }
        },
    )


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    started = time.perf_counter()
    candidate = request.headers.get("X-Request-ID", "")
    request_id = (
        candidate if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", candidate) else uuid.uuid4().hex[:16]
    )
    response = await rate_limit_middleware(request, call_next, settings.rate_limit_per_minute)
    route = request.scope.get("route")
    endpoint = getattr(route, "path", "unmatched")
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        status=str(response.status_code),
    ).inc()
    REQUEST_DURATION.labels(method=request.method, endpoint=endpoint).observe(
        time.perf_counter() - started
    )
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health", tags=["operations"])
async def health_check():
    return {
        "status": "healthy",
        "version": settings.app_version,
        "timestamp": datetime.now(UTC).isoformat(),
    }


@app.get("/ready", tags=["operations"])
async def readiness_check():
    checks = {"database": "disconnected", "cache": "disconnected"}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "connected"
    except Exception:
        pass
    try:
        if cache_service.redis:
            await cache_service.redis.ping()
            checks["cache"] = "connected"
    except Exception:
        pass
    ready = all(value == "connected" for value in checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", **checks},
    )


@app.get("/metrics", include_in_schema=False)
async def metrics():
    return Response(
        content=generate_latest(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


app.include_router(api_router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
async def root():
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "repository": "https://github.com/sajadxdp0/lexora-ai",
    }


def run() -> None:
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )


if __name__ == "__main__":
    run()
