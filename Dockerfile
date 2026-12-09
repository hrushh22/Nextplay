FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
# dependencies first, so the layer is reused when only the code changes
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project --group torch --group ann --group serve
COPY src ./src
RUN uv sync --locked --no-dev --group torch --group ann --group serve
ENV PATH="/app/.venv/bin:$PATH" NEXTPLAY_ARTIFACTS=/artifacts
EXPOSE 8000
CMD ["uvicorn", "nextplay.serving.app:from_environment", "--factory", "--host", "0.0.0.0", "--port", "8000"]
