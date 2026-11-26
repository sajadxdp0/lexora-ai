# Lexora performance

## Verified checks

- The deterministic retrieval probe passes all three synthetic cases at top-k 3.
- CI runs unit tests with coverage, static checks, dependency audit, migration verification, and a container import smoke test.

No production latency, throughput, provider-cost, or large-corpus benchmark has been measured. Do not cite p95 or RPS values.

## Instrumented signals

- `http_requests_total` by method, matched route template, and status.
- `http_request_duration_seconds` by method and matched route template.
- `/ready` database and Redis connectivity.
- Structured request IDs and application logs.

## Next measurements

1. Upload-to-queryable ingestion latency by file type and size.
2. Embedding plus FAISS retrieval latency at 100, 1k, and 10k chunks per user.
3. Non-streaming total latency and streaming time-to-first-token.
4. Redis hit rate, Celery queue depth, and database pool waits.
5. Embedding recall@k, MRR, citation support, and answer faithfulness on labeled documents.

Use representative messy documents and provider rate limits. Record p50/p95, error rate, and cost per successful answer.

