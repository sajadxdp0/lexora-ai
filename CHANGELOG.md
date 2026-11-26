# Changelog

## 1.1.0 — 2026-11-25

### Product

- Added API-key creation, listing, rotation by replacement, and deletion.
- Added source events and terminal error events to streaming chat.
- Added complete, interrupted, and failed message states so partial turns are preserved.
- Added filename-enriched citations and first-message conversation titles.
- Fixed TXT and Markdown upload validation.

### Reliability

- Replaced process-local stale FAISS access with locked, atomic, reloadable snapshots.
- Made document processing idempotent and retrieval cache invalidation explicit.
- Added bounded uploads, parser limits, embedding batches, and configured FAISS dimensions.
- Made provider calls asynchronous and added timeout/retry configuration.
- Added constrained pagination and document ownership validation.

### Security

- Removed default JWT secrets and added production configuration validation.
- Made refresh-token rotation atomic and Redis revocation fail closed.
- Replaced spoofable in-memory rate limiting with Redis fixed-window limits.
- Hashed API keys at rest and removed long-lived refresh tokens from URLs.
- Bound Prometheus label cardinality and standardized error responses.

### Engineering

- Migrated packaging and dependencies to `pyproject.toml` with `uv.lock`.
- Replaced LangChain and python-jose with direct OpenAI and PyJWT integrations.
- Added Alembic baseline and hardening migrations.
- Added a non-root Docker image, root Compose stack, health checks, and migration-aware startup.
- Expanded CI to lint, type-check, test, audit dependencies, verify migrations, and smoke-test the image.
- Added project branding, launch copy, contributor guidance, and refreshed documentation.
