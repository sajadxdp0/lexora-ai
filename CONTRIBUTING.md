# Contributing to Lexora

Thanks for improving Lexora. Keep changes focused, typed, and covered by the narrowest useful test.

## Development setup

Requirements: Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sajadxdp0/lexora-ai.git
cd lexora-ai
cp .env.example .env
# Set SECRET_KEY and OPENAI_API_KEY in .env.
uv sync --extra dev
uv run pre-commit install
```

Tests use in-memory SQLite and fake Redis; they do not call OpenAI or external services.

## Commands

```bash
make lint       # formatting, imports, flake8, mypy
make test       # unit tests with coverage
make format     # apply Black and isort
make audit      # dependency vulnerability audit
make migrate    # apply Alembic migrations
```

## Change requirements

- Preserve tenant isolation: every document, conversation, message, API key, and vector operation must be user-scoped.
- Add or update Alembic migrations for schema changes. Never use `create_all` as a runtime migration strategy.
- Keep provider network calls asynchronous. Move CPU-bound parsing and FAISS work off the event loop.
- Do not log secrets, API keys, refresh tokens, or private document content.
- Add regression tests for consumer-visible behavior. Avoid tests that only assert wiring or source text.
- Update the README and relevant `docs/` pages when behavior or operations change.

## Pull requests

Include the problem, the chosen fix, verification commands, and any migration or deployment impact. Keep unrelated cleanup in a separate pull request.

## Security reports

Do not open public issues for vulnerabilities. Follow [SECURITY.md](SECURITY.md).
