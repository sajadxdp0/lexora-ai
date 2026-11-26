# Lexora security

## Authentication and authorization

- Passwords use bcrypt with a 72-byte cap.
- PyJWT validates signature, algorithm, token type, subject, expiry, and `jti`.
- Refresh rotation atomically claims the old token in Redis before issuing replacements.
- Logout and revoked-token checks fail closed during Redis outages.
- API keys are SHA-256 hashed, expire optionally, and are accepted through `X-API-Key`.
- Documents, conversations, messages, caches, vectors, and worker tasks are user-scoped.

## Input and resource controls

- Uploads stream through a configured byte cap before storage.
- PDF page/extracted-character limits and DOCX uncompressed-byte limits bound parser work.
- Pagination and chat/document list sizes are constrained.
- Redis rate limiting uses the socket peer unless the immediate peer is a trusted proxy.
- Prometheus labels use matched route templates rather than raw paths.

## Configuration and deployment

Production settings reject placeholder secrets, missing OpenAI credentials, wildcard CORS, development database credentials, and unauthenticated Redis. Compose keeps data services internal, uses authenticated Redis, and runs a non-root application user.

## Boundaries

FAISS is single-node. Public registration has no invitation or email-verification flow. Chat lacks idempotency keys. No WAF, malware scanner, APM, or secret manager is bundled. Retrieved context is sent to OpenAI.

See [SECURITY.md](../SECURITY.md) for reporting and deployment requirements.

