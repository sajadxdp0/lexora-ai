# Lexora engineering decisions

- **PostgreSQL + SQLAlchemy:** relational ownership and chat history fit a transactional database. SQLite is a test substitute, not a production backend.
- **Alembic:** `create_all` cannot evolve existing schemas. Runtime startup uses versioned migrations; CI verifies upgrade and metadata parity.
- **Redis:** shared fixed-window rate limits, token revocation, atomic refresh claims, retrieval caching, and Celery transport. Authentication fails closed when Redis is unavailable.
- **Direct OpenAI SDK:** the application only needs chat and embedding calls. Removing LangChain reduced dependency surface and made async behavior explicit.
- **PyJWT + bcrypt:** typed JWT validation and direct password hashing replace wrappers with unnecessary dependency risk.
- **Per-user FAISS snapshots:** strong tenant isolation with a small operational footprint. Locks, atomic manifests, and reloads make API/worker processes coherent on one node. pgvector is the multi-host path.
- **Celery background ingestion:** parsing and embedding stay out of API workers while sharing the same document service as inline mode.
- **Message lifecycle states:** complete, interrupted, and failed rows preserve partial output and keep incomplete turns out of model history.
- **Route-template metrics:** raw URL labels allow cardinality attacks; matched templates keep the metric surface bounded.
- **uv lock:** exact direct versions plus a transitive lock make local, CI, and container dependency resolution consistent.

## Deferred work

pgvector, object storage, malware scanning, chat idempotency, hybrid retrieval/reranking, labeled quality evaluations, a web client, and production load benchmarks.

