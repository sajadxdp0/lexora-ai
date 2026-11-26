# Lexora product and engineering audit

Audit date: 2026-11-25  
Scope: application code, tests, authentication, ingestion, retrieval, chat/SSE, persistence, Docker, CI, dependencies, and documentation.

## Baseline

| Check | Observed result |
|---|---|
| Unit tests | 35 passed |
| Application coverage | 50% |
| Black / isort / flake8 | Passed |
| mypy | 46 errors across 15 files |
| Dependency audit | 171 known vulnerabilities across 13 pinned/resolved packages |
| Retrieval smoke probe | 3/3 synthetic cases at top-k 3 |
| Compose paths | Invalid build context and bind-mount paths |
| Runtime formats | TXT and MD uploads rejected despite being advertised |

The dependency count includes advisory duplicates reported by `pip-audit`; it is a baseline signal, not a count of unique exploitable flaws.

## Priority findings and remediation

| Severity | Finding | Upgrade |
|---|---|---|
| Critical | Public placeholder JWT secret and insecure shipped environment | Required secret, production validation, no environment file in image |
| High | PostgreSQL/Redis exposed with weak or no credentials | Internal-only data services, authenticated Redis, non-default PostgreSQL user |
| High | Revocation failed open and refresh rotation raced | Strict Redis auth operations and atomic refresh claim |
| High | Spoofable, unbounded in-memory rate limiting | Shared Redis fixed-window limiter with trusted-proxy handling |
| High | Unbounded uploads and parser expansion | Streaming byte cap plus PDF/text/DOCX resource limits |
| High | Raw URL paths created unbounded metric series | Matched route-template labels |
| High | API and Celery could race or stale-read FAISS files | Interprocess locks, atomic snapshots, reloads, consistency checks |
| High | Background task ownership was not bound to the document | Document/user-bound worker lookup |
| High | Compose could not build or start as documented | Root Compose file, correct context, required configuration, health checks |
| Medium | Deleted/new documents left stale retrieval results | Explicit user retrieval-cache invalidation |
| Medium | Synchronous provider/parser calls blocked the event loop | Async OpenAI APIs and thread-offloaded CPU/disk work |
| Medium | SSE failures lost partial assistant output | Complete/interrupted/failed message states and terminal error events |
| Medium | No schema migration path | Alembic baseline and hardening revisions |
| Medium | Vulnerable and excessive dependency surface | Direct OpenAI/PyJWT/bcrypt integrations, upgraded locked stack |
| Medium | API-key table had no product surface | Hashed API-key create/list/delete and authentication |
| Low | Unconstrained pagination and inconsistent errors | Query constraints and standard error envelopes |

## Release foundations added

- `pyproject.toml` packaging with exact dependencies and development extras.
- `uv.lock` for reproducible local, CI, and container resolution.
- Alembic migrations and metadata-parity checks.
- Non-root Docker image and migration-aware entrypoint.
- Root Compose stack with private data services and shared upload/vector volumes.
- CI for formatting, lint, typing, tests, retrieval smoke evaluation, dependency audit, migrations, and image import.
- Regression tests for configuration, operations, authentication, API keys, ingestion, vectors, retrieval, chat, and streaming.
- Project logo, README, launch copy, hashtags, changelog, contributor guide, and refreshed technical documentation.

## Final verification

| Check | Result |
|---|---|
| Unit and regression tests | 188 passed |
| Application coverage | 79% including branches |
| Black / isort / flake8 | Passed |
| mypy | No issues in 35 application files |
| Dependency audit | No known vulnerabilities in published dependencies |
| Retrieval smoke probe | 3/3 synthetic cases at top-k 3 |
| Compose configuration | Valid |
| Docker image | Built successfully; application import passed |
| PostgreSQL migrations | `0001_initial` and `0002_product_hardening` applied; `alembic check` found no drift |
| API documentation | Swagger UI rendered with version 1.1.0 and all route groups |

The test run emits three non-failing warnings: one intentional extreme-float validation case and two Python 3.12 multiprocessing fork deprecations in the concurrency test.

## Remaining product boundaries

- FAISS is single-node. Multi-host API/worker deployment requires pgvector or another shared vector database.
- Chat idempotency keys are not implemented; uncertain client retries can duplicate turns.
- Public registration has no invitation or email-verification workflow.
- No bundled WAF, malware scanner, APM, secret manager, object storage, or web client.
- Semantic retrieval quality, citation faithfulness, latency, throughput, and provider cost still need representative benchmarks.
- Retrieved context is sent to OpenAI and remains subject to the deployer's data-handling policy.
