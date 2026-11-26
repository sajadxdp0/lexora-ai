# Lexora API

Base path: `/api/v1`. OpenAPI UI: `/docs`.

## Operations

- `GET /health` — process health and version.
- `GET /ready` — database and Redis checks; returns 200 or 503.
- `GET /metrics` — Prometheus text format.

## Authentication

- `POST /auth/register` — email, password, optional full name; returns 201.
- `POST /auth/login` — OAuth2 form (`username`, `password`); returns access and refresh tokens.
- `POST /auth/refresh` — JSON `{"refresh_token": "..."}`; atomically rotates the pair.
- `POST /auth/logout` — Bearer token; revokes the current access token.
- `GET /auth/me` — current user.

Use `Authorization: Bearer <token>` or `X-API-Key: <key>` on protected routes.

## API keys

- `POST /api-keys` — JSON `{name?, expires_in_days?}`; returns the raw key once.
- `GET /api-keys` — lists key metadata without secrets.
- `DELETE /api-keys/{id}` — revokes a key; returns 204.

## Documents

- `POST /documents` — multipart `file`; PDF, TXT, MD, or DOCX; returns 201.
- `GET /documents?skip=0&limit=20` — `skip >= 0`, `1 <= limit <= 100`.
- `GET /documents/{id}` — metadata.
- `GET /documents/{id}/status` — processing state and error.
- `DELETE /documents/{id}` — removes database, file, and vector data; returns 204.

Uploads are bounded by `MAX_FILE_SIZE`. Parser limits apply after upload.

## Chat

- `POST /chat/message` — JSON `{message, conversation_id?, document_ids?}`.
- `POST /chat/stream` — same request; returns `text/event-stream`.
- `GET /chat/conversations?skip=0&limit=20`.
- `POST /chat/conversations` — JSON `{title?}`.
- `GET /chat/conversations/{id}` — messages.
- `DELETE /chat/conversations/{id}` — returns 204.

Document filters are validated against the current user and must reference completed documents.

### SSE events

| Type | Fields |
|---|---|
| `sources` | `conversation_id`, `sources` |
| `chunk` | `conversation_id`, `content` |
| `done` | `conversation_id`, `sources` |
| `error` | `conversation_id`, `message` |

`done` is emitted only after successful assistant-message persistence. Partial output is persisted as interrupted when a stream disconnects; provider failures are persisted as failed.

## Errors and limits

Errors use `{"error": {"code", "message", "details?}}`. API routes are rate-limited through Redis; 429 responses include `Retry-After`. Responses include `X-Request-ID`.

