# Security Policy

## Supported versions

Security fixes target the latest released version and `main`. Upgrade before deploying older revisions.

## Reporting a vulnerability

Email `abdullasajad01@gmail.com` with the affected version or commit, reproduction steps, and impact. Do not open public issues for sensitive reports. Expect an initial response within 7 days.

Never include real secrets, API keys, access tokens, or private document content in a report.

## Deployment requirements

- Set a unique `SECRET_KEY` of at least 32 characters and rotate any previously exposed secret.
- Use an OpenAI key with appropriate spending limits.
- Use authenticated Redis and PostgreSQL services on private networks.
- Terminate HTTPS at a trusted reverse proxy or load balancer.
- Set an explicit `CORS_ORIGINS` allowlist and `TRUSTED_PROXY_IPS` proxy list.
- Run Alembic migrations as a controlled deployment step.
- Back up PostgreSQL, uploaded files, and FAISS snapshots together.

## Implemented controls

- Bcrypt password hashing with a 72-byte input limit.
- JWT type, subject, expiry, and token-ID validation.
- Atomic refresh-token rotation and Redis-backed revocation that fails closed.
- SHA-256 API-key storage; raw keys are shown only once.
- User-scoped document, conversation, message, cache, and vector access.
- Bounded uploads and parser resource limits.
- Shared Redis rate limiting with trusted-proxy-aware client identification.
- Route-template Prometheus labels and standardized error responses.
- Non-root containers and dependencies locked in `uv.lock`.

## Known boundaries

- FAISS snapshots require a shared filesystem and are single-node. Use pgvector before running API/worker replicas across hosts.
- Registration is public. Add invitation, email verification, or an upstream identity provider for controlled access.
- Chat requests do not yet support idempotency keys; client retries after an uncertain response can duplicate turns.
- The project does not provide a WAF, malware scanner, APM, or secret manager.
- Retrieved context is sent to OpenAI. Apply your organization's data-handling policy before ingestion.

See [docs/security.md](docs/security.md) for implementation details.

