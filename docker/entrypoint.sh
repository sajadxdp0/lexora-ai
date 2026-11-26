#!/bin/sh
set -eu

if [ "${1:-}" = "uvicorn" ]; then
    /app/.venv/bin/alembic upgrade head
fi

exec "$@"
