# Lexora database

## Relational data

PostgreSQL stores users, documents, conversations, messages, and API keys through async SQLAlchemy. Production pooling defaults to 20 connections plus 10 overflow with pre-ping enabled. Tests use in-memory SQLite.

UUID primary keys and cascading foreign keys enforce ownership relationships. JSON columns store document metadata, vector IDs, and message sources. Message rows include completion status and safe error metadata.

## Migrations

Alembic is the only runtime schema path:

```bash
uv run alembic upgrade head
uv run alembic check
```

Revision `0001_initial` represents the previous `create_all` schema. Revision `0002_product_hardening` adds message state, query indexes, and API-key hash constraints. Existing development databases can be stamped to `0001_initial` only after verifying that their schema matches; see [DEPLOYMENT.md](../DEPLOYMENT.md).

## Files and vectors

Uploaded files live under `UPLOAD_DIR`. Per-user FAISS snapshots live under `FAISS_INDEX_PATH/<user-id>/` with locked, atomic, versioned index and metadata files. Legacy `index.faiss` and `metadata.json` snapshots remain readable.

Back up PostgreSQL, uploads, and FAISS snapshots as one consistent set. FAISS is single-node; migrate to pgvector before deploying independent API/worker hosts.

