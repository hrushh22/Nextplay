.PHONY: setup lint types test check data

setup:
	uv sync --locked --group bpr

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

test:
	uv run pytest -q

check: lint types test

data:
	uv run --group kaggle --group dvc dvc repro
