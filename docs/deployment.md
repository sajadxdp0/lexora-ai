# Lexora deployment

The supported local stack is the root [`compose.yaml`](../compose.yaml). See [DEPLOYMENT.md](../DEPLOYMENT.md) for setup, migrations, production controls, backups, and rollback.

- Services: PostgreSQL 15, authenticated Redis 7, FastAPI, and Celery.
- The API runs Alembic migrations before Uvicorn starts.
- PostgreSQL and Redis are internal-only; the API publishes port 8000.
- Uploads and FAISS snapshots use shared named volumes.
- The image installs from `uv.lock`, runs as a non-root user, and contains no environment file.

Production requires HTTPS, a trusted proxy, private data services, secret management, monitoring, backups, and a single shared filesystem node for FAISS. Use pgvector before multi-host deployment.

