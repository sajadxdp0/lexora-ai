# Lexora deployment guide

## Docker Compose

Requirements: Docker with Compose v2 and an OpenAI API key.

```bash
git clone https://github.com/sajadxdp0/lexora-ai.git
cd lexora-ai
cp .env.example .env
```

Set these values in `.env`:

- `SECRET_KEY`: unique random value, at least 32 characters.
- `OPENAI_API_KEY`: provider credential.
- `POSTGRES_PASSWORD`: URL-safe database password.
- `REDIS_PASSWORD`: URL-safe Redis password.

Generate secrets with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Start the stack:

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f app
```

Services:

| Service | Purpose | Host exposure |
|---|---|---|
| `app` | FastAPI API and migration-aware startup | `localhost:8000` |
| `celery-worker` | Background document processing | None |
| `postgres` | PostgreSQL 15 | Internal network only |
| `redis` | Authenticated Redis with AOF | Internal network only |

Open http://localhost:8000/docs. Readiness is available at `/ready`.

## Configuration

Compose injects container hostnames and credentials. Host-native development uses the localhost URLs in `.env.example`.

For production, set `ENVIRONMENT=production`. Startup then rejects:

- Placeholder or short JWT secrets.
- Missing or placeholder OpenAI credentials.
- Wildcard CORS origins.
- Development PostgreSQL credentials.
- Unauthenticated or loopback Redis URLs.

Keep `DOCUMENT_PROCESSING_MODE=background` when running the worker. The Compose stack sets this automatically.

## Database migrations

The API entrypoint runs `alembic upgrade head` before Uvicorn starts. The worker does not run migrations.

For an external deployment, run migrations as a separate controlled job:

```bash
uv run alembic upgrade head
uv run alembic check
```

### Existing development databases

Databases created by the old `create_all` startup match revision `0001_initial`. Verify that assumption, then adopt the migration history:

```bash
uv run alembic stamp 0001_initial
uv run alembic upgrade head
```

Do not stamp a database whose schema differs. Reconcile it manually or restore a backup first.

## Production checklist

- Use managed PostgreSQL and Redis with encryption, backups, alerts, and restricted network access.
- Store secrets in a secret manager; never bake `.env` into an image.
- Put the API behind HTTPS, a trusted proxy, request-size limits, and optional WAF rules.
- Set `TRUSTED_PROXY_IPS` to the proxy's actual IP or CIDR support in the outer proxy. Do not trust arbitrary forwarding headers.
- Restrict `CORS_ORIGINS` to known frontends.
- Scrape `/metrics` from a private monitoring network.
- Alert on `/ready` failures, 5xx rates, p95 latency, Redis errors, Celery queue depth, and database pool exhaustion.
- Apply OpenAI spending limits and data-retention policy.
- Run registration controls at the edge if public sign-up is not desired.

## Storage and backups

Compose uses named volumes for PostgreSQL, Redis, uploads, and FAISS snapshots.

Back up as one consistent set:

1. PostgreSQL snapshot.
2. `uploads` volume.
3. `data/faiss` volume.

FAISS locking and atomic snapshots protect against process races and partial writes; they do not replace backups. Retention and deletion jobs must cover all three stores.

## Scaling boundaries

The current FAISS implementation supports multiple API/worker processes on one shared filesystem. It does not support independent hosts with separate volumes. Before multi-host deployment:

1. Move vectors and chunk metadata to pgvector or another shared vector database.
2. Move uploads to object storage with lifecycle rules.
3. Run one controlled migration job before rolling application replicas.
4. Load-test retrieval, streaming, ingestion, and provider quotas with representative documents.

## Rollback

Application rollbacks must remain compatible with the current schema. Apply forward fixes where possible. If a downgrade is required:

```bash
uv run alembic downgrade -1
```

Test downgrade behavior on a restored database copy before using it in production.

## Useful commands

```bash
docker compose logs -f app celery-worker
docker compose exec app /app/.venv/bin/alembic current
docker compose exec app /app/.venv/bin/alembic upgrade head
docker compose down
```

`docker compose down -v` deletes all database, cache, upload, and vector data. Use it only for disposable environments.

