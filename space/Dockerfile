# Hugging Face Space: the FastAPI service from the nextplay repository, on port 7860.
# The catalogue is SQLite and the user history cache is in memory (no Redis or Postgres on a Space).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
RUN useradd -m -u 1000 user
ARG REPO=https://github.com/hrushh22/nextplay.git
ARG REF=main
RUN git clone --depth 1 --branch ${REF} ${REPO} /app && chown -R user /app
USER user
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
RUN uv sync --locked --no-dev --group torch --group serve
# Serving artifacts (tower.pt, ranker.pt, calibrator.npz, items.npz, similar.npz, vectors.npy, titles.tsv, ONNX
# graphs) are the Space's own files under artifacts/. Without them the service builds random synthetic artifacts.
COPY --chown=user artifacts /artifacts
ENV PATH="/app/.venv/bin:$PATH" NEXTPLAY_ARTIFACTS=/artifacts NEXTPLAY_RUNTIME=onnx NEXTPLAY_INDEX=exact \
    NEXTPLAY_CATALOG_DB=/tmp/catalog.sqlite NEXTPLAY_SYNTHETIC_ITEMS=3000
EXPOSE 7860
CMD ["uvicorn", "nextplay.serving.app:from_environment", "--factory", "--host", "0.0.0.0", "--port", "7860"]
