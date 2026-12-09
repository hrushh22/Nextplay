.PHONY: setup lint types test gate check data

setup:
	uv sync --locked --group bpr --group torch --group ann --group serve

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

test:
	uv run pytest -q

gate:
	uv run python scripts/readme_results.py --check

check: lint types test gate

data:
	uv run --group kaggle --group dvc dvc repro
