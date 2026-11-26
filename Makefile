.PHONY: install run migrate test lint format audit docker

install:
	uv sync --extra dev

migrate:
	uv run alembic upgrade head

run:
	uv run alembic upgrade head
	uv run uvicorn app.main:app --reload

test:
	uv run pytest tests/unit -q

lint:
	uv run black --check app tests scripts
	uv run isort --check-only app tests scripts
	uv run flake8 app tests scripts --max-line-length=100 --extend-ignore=E203,E402,W503
	uv run mypy app

format:
	uv run black app tests scripts
	uv run isort app tests scripts

audit:
	uv export --frozen --no-dev --no-hashes --output-file /tmp/lexora-requirements.txt
	uvx --python 3.11 pip-audit -r /tmp/lexora-requirements.txt

docker:
	docker compose up --build -d
