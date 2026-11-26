# Lexora architecture

## Request flow

```mermaid
flowchart LR
    Client --> API[FastAPI]
    API --> DB[(PostgreSQL)]
    API --> Redis[(Redis)]
    API --> OpenAI[OpenAI]
    API --> Vectors[(Per-user FAISS)]
    API -->|background mode| Worker[Celery]
    Worker --> DB
    Worker --> OpenAI
    Worker --> Vectors
```

## Authentication

JWT access tokens use PyJWT and bcrypt protects passwords. Refresh tokens rotate through an atomic Redis `SET NX EX` claim. Logout and authentication checks fail closed when revocation storage is unavailable. API keys are SHA-256 hashed at rest and accepted through `X-API-Key`.

## Ingestion

Uploads stream through a byte cap, then follow one pipeline:

1. Validate canonical extension and sanitized filename.
2. Persist the uploaded file and document row.
3. Parse with page, character, and decompression limits.
4. Chunk with configured overlap.
5. Generate embeddings in batches.
6. Atomically replace the document's vectors in its user snapshot.
7. Mark the document complete and invalidate that user's retrieval cache.

Inline mode runs the same service in the request path with blocking work moved to threads. Compose uses background mode and Celery.

## Vectors

Each user has a FAISS `IndexFlatL2` snapshot directory. Writes use an interprocess lock, versioned index/metadata files, and an atomically replaced manifest. Readers reload when the manifest changes. Corrupt snapshots fail closed instead of being replaced with an empty index.

This design supports API and worker processes on one shared filesystem. It is not a multi-host vector database.

## Retrieval and chat

Query embeddings and FAISS searches run asynchronously, with disk search moved to a thread. Filtered retrieval applies document selection before top-k truncation. Chat validates ownership and completed status, retrieves context, and calls OpenAI directly.

Redis caches user/query/document-filter retrieval results. Ingestion and deletion invalidate the user's retrieval namespace.

SSE emits `sources`, `chunk`, and `done`; handled failures emit terminal `error`. Message rows track `complete`, `interrupted`, or `failed` state.

## Operations

Alembic owns schema changes. `/ready` checks PostgreSQL and Redis. Prometheus uses matched route templates to bound label cardinality. Structured logs include request IDs. The container entrypoint migrates before Uvicorn starts.

