# Lexora product guide

## What Lexora is

Lexora is a self-hostable document Q&A API. It turns PDFs, TXT, Markdown, and DOCX files into grounded answers with source citations.

The product includes authentication, API keys, document lifecycle management, background ingestion, retrieval caching, conversation history, streaming responses, database migrations, health checks, and metrics.

## User workflow

1. Register or sign in and receive an access token and rotating refresh token.
2. Optionally create an API key for programmatic access.
3. Upload documents and poll their processing status.
4. Ask a question across all completed documents or a selected subset.
5. Receive an answer with source passages, filenames, scores, and vector IDs.
6. Stream responses or review persisted conversation history.
7. Delete documents or conversations when their data is no longer needed.

## Ingestion states

| State | Meaning |
|---|---|
| `pending` | Record created; processing has not started |
| `queued` | Celery task submitted |
| `processing` | Extraction, chunking, or embedding in progress |
| `completed` | Vectors are queryable |
| `failed` | Processing failed; inspect `error_message` |

## Deployment

```bash
cp .env.example .env
# Configure secrets and OpenAI credentials.
docker compose up --build -d
```

The stack includes PostgreSQL, authenticated Redis, the API, and a Celery worker. See [DEPLOYMENT.md](../DEPLOYMENT.md).

## Verification

```bash
uv sync --extra dev
make lint
make test
make audit
uv run python scripts/eval_retrieval.py --top-k 3
```

Tests require no live OpenAI key. The retrieval probe is a chunking/keyword smoke test, not a semantic benchmark.

## Current boundaries

- FAISS supports one shared filesystem node; multi-host deployments need pgvector or another shared vector store.
- Chat idempotency keys and a first-party web UI are not implemented.
- Semantic recall, citation faithfulness, latency, and throughput lack representative production benchmarks.
- Uploaded context is sent to OpenAI.

## Roadmap

1. Shared pgvector storage.
2. Hybrid retrieval and reranking.
3. Labeled quality evaluations.
4. Object storage and malware scanning.
5. Chat idempotency and a web client.

