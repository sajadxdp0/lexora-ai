<img src="assets/lexora-logo.svg" width="360" alt="Lexora — Document Intelligence">

[![CI](https://img.shields.io/github/actions/workflow/status/sajadxdp0/lexora-ai/ci.yml?branch=main)](https://github.com/sajadxdp0/lexora-ai/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Code style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://black.readthedocs.io/)

**Lexora is a self-hostable document Q&A API with grounded answers, source citations, and streaming responses.**

Upload PDFs, TXT, Markdown, or DOCX files. Lexora extracts and chunks them, creates per-user embeddings, retrieves relevant passages, and generates answers through OpenAI. Every answer includes the sources used to produce it.

## Features

- **Grounded chat** — non-streaming and SSE responses with document citations.
- **Private by isolation** — user-scoped database records, cache keys, and FAISS indexes.
- **Production authentication** — bcrypt, rotating JWT refresh tokens, Redis revocation, and API keys.
- **Background ingestion** — bounded uploads, parser limits, embedding batches, and Celery processing.
- **Durable vector snapshots** — interprocess locking, atomic writes, reloads, and corruption checks.
- **Operational foundations** — Alembic migrations, health/readiness probes, Prometheus metrics, structured logs, and request IDs.
- **Release discipline** — locked dependencies, lint/type/test CI, dependency audits, migration checks, and Docker smoke tests.

## Stack

Python 3.11/3.12 · FastAPI · PostgreSQL · SQLAlchemy · Alembic · Redis · Celery · FAISS · OpenAI · Docker Compose

## Quick start with Docker

Requirements: Docker with Compose and an OpenAI API key.

```bash
git clone https://github.com/sajadxdp0/lexora-ai.git
cd lexora-ai
cp .env.example .env
```

In `.env`, set a unique `SECRET_KEY`, `OPENAI_API_KEY`, `POSTGRES_PASSWORD`, and `REDIS_PASSWORD`. Generate URL-safe secrets with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Start the full stack:

```bash
docker compose up --build -d
docker compose ps
```

The app container applies Alembic migrations before starting Uvicorn. Open:

- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health
- Readiness: http://localhost:8000/ready

The Compose stack runs PostgreSQL, authenticated Redis, the API, and a Celery worker. Database and Redis ports are not published to the host.

## Native development

Requirements: Python 3.11/3.12, [uv](https://docs.astral.sh/uv/), PostgreSQL, Redis, and an OpenAI API key.

```bash
uv sync --extra dev
cp .env.example .env
# Configure SECRET_KEY, OPENAI_API_KEY, DATABASE_URL, and REDIS_URL.
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

In a second terminal, run the worker when using background ingestion:

```bash
uv run celery -A app.tasks.celery_app worker --loglevel=info
```

Tests use in-memory SQLite and fake Redis. They do not call OpenAI or external services.

## Architecture

```mermaid
flowchart LR
    Client[API client] --> FastAPI[FastAPI]
    FastAPI --> Postgres[(PostgreSQL)]
    FastAPI --> Redis[(Redis)]
    FastAPI --> OpenAI[OpenAI]
    FastAPI --> FAISS[(Per-user FAISS)]
    Client -->|Upload| FastAPI
    FastAPI -->|Background job| Celery[Celery worker]
    Celery --> Postgres
    Celery --> OpenAI
    Celery --> FAISS
```

See [architecture](docs/architecture.md) for request flow and persistence details.

## API

Base path: `/api/v1`. Interactive OpenAPI documentation is available at `/docs`.

| Area | Endpoints |
|---|---|
| Auth | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me` |
| API keys | `POST /api-keys`, `GET /api-keys`, `DELETE /api-keys/{id}` |
| Documents | `POST /documents`, `GET /documents`, `GET /documents/{id}`, `GET /documents/{id}/status`, `DELETE /documents/{id}` |
| Chat | `POST /chat/message`, `POST /chat/stream` |
| Conversations | `GET/POST /chat/conversations`, `GET/DELETE /chat/conversations/{id}` |

Authenticate with `Authorization: Bearer <access-token>` or `X-API-Key: <api-key>`.

### Ask a question

```bash
curl http://localhost:8000/api/v1/chat/message \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is the refund policy?",
    "document_ids": ["document-uuid"]
  }'
```

Response:

```json
{
  "message": "Refunds are available within 30 days...",
  "conversation_id": "conversation-uuid",
  "sources": [
    {
      "document_id": "document-uuid",
      "filename": "refund-policy.pdf",
      "text": "Refunds are available within 30 days...",
      "score": 0.42,
      "vector_id": "vec_0"
    }
  ]
}
```

### Streaming events

`POST /chat/stream` returns `text/event-stream` events in this order:

| Event | Purpose |
|---|---|
| `sources` | Citations retrieved before generation |
| `chunk` | Incremental answer text |
| `done` | Successful completion with conversation ID and sources |
| `error` | Terminal safe error; no `done` event follows |

See the [API guide](docs/api.md) for payloads and error semantics.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `SECRET_KEY` | JWT signing secret; required, minimum 32 characters | None |
| `OPENAI_API_KEY` | OpenAI credentials; required for embeddings and chat | None |
| `DATABASE_URL` | Async PostgreSQL URL | Local development URL |
| `REDIS_URL` | Authenticated Redis URL | Local development URL |
| `DOCUMENT_PROCESSING_MODE` | `inline` or `background` | `inline`; Compose uses `background` |
| `MAX_FILE_SIZE` | Maximum upload bytes | 50 MiB |
| `OPENAI_EMBEDDING_MODEL` | Embedding model | `text-embedding-3-small` |
| `OPENAI_MODEL` | Chat model | `gpt-4o-mini` |
| `RATE_LIMIT_PER_MINUTE` | Shared Redis rate limit | 60 |
| `TRUSTED_PROXY_IPS` | Proxies allowed to supply forwarding headers | Loopback |
| `CORS_ORIGINS` | Comma-separated browser origins | Local development origins |

Production startup rejects placeholder secrets, missing OpenAI credentials, wildcard CORS, development database credentials, and unauthenticated Redis.

## Verification

```bash
make lint
make test
make audit
uv run python scripts/eval_retrieval.py --top-k 3
uv run alembic check
```

The retrieval probe is a deterministic keyword-recall smoke test, not a semantic-quality benchmark. See [EVAL.md](EVAL.md).

## Security and limits

- Refresh tokens rotate atomically; revoked-token checks fail closed when Redis is unavailable.
- Uploads are bounded before parsing; PDF pages, extracted text, and DOCX expansion are capped.
- Prometheus labels use route templates, not raw document IDs or arbitrary paths.
- FAISS snapshots support multiple processes on one shared filesystem. Multi-host deployments require a shared vector database such as pgvector.
- Lexora sends retrieved context to OpenAI. Review your provider's data-processing terms before uploading sensitive material.
- Chat idempotency keys, a web UI, hybrid retrieval, and production load benchmarks are not implemented yet.

Read [SECURITY.md](SECURITY.md) before public deployment.

## Documentation

[Product guide](docs/PRODUCT.md) · [API](docs/api.md) · [Architecture](docs/architecture.md) · [Database](docs/database.md) · [Security](docs/security.md) · [Audit](docs/AUDIT.md) · [Deployment](DEPLOYMENT.md) · [Engineering decisions](docs/engineering-decisions.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Roadmap

1. pgvector for multi-host vector storage.
2. Hybrid lexical/semantic retrieval and optional reranking.
3. Labeled retrieval, citation, and faithfulness evaluations.
4. Object storage and malware scanning for uploads.
5. Chat idempotency and a first-party web client.

## Launch

Ready-to-post copy and hashtags: [LAUNCH.md](LAUNCH.md).

## License

[MIT](LICENSE).

