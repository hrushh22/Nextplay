"""The HTTP service.

GET  /health
POST /events      {user, item, ts}        store the event for the user and append it to the log
GET  /recommend   ?user=...&k=10          top items for a stored user; popular items if there is no history
POST /recommend   {history: [...], k}     the same for a history sent in the request

Both /recommend forms take `explain=true` (query parameter, or `explain` in the body): each item then carries a `why`
with its nearest history item, its candidate source and the feature groups that raise its logit most. Items carry
their `title` when a catalogue is configured.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from nextplay.serving import catalog as catalogs
from nextplay.serving.catalog import Catalog
from nextplay.serving.engine import Engine, rss_bytes
from nextplay.serving.store import EventLog, HistoryStore, MemoryLog, MemoryStore


class Event(BaseModel):
    user: str
    item: int = Field(ge=0)
    ts: int | None = None


class Query(BaseModel):
    history: list[int] = Field(min_length=1)
    k: int = Field(10, ge=1, le=100)
    explain: bool = False


def now_ms() -> int:
    return int(time.time() * 1000)


def create_app(
    engine: Engine, store: HistoryStore | None = None, log: EventLog | None = None, catalog: Catalog | None = None
) -> FastAPI:
    store = store if store is not None else MemoryStore()
    log = log if log is not None else MemoryLog()
    app = FastAPI(title="nextplay")

    def respond(hits: list[Any], timings: dict[str, float], source: str) -> dict[str, Any]:
        titles = catalog.titles([h.item for h in hits]) if catalog is not None else {}
        items = []
        for h in hits:
            row: dict[str, Any] = {"item": h.item, "score": h.score, "probability": h.probability}
            if h.item in titles:
                row["title"] = titles[h.item]
            if h.why is not None:
                row["why"] = h.why
            items.append(row)
        return {"source": source, "items": items, "timings": timings}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "items": len(engine.table.count),
            "events_logged": log.count(),
            "runtime": "onnx" if engine.onnx is not None else "torch",
            **engine.load_stats,
            "rss_bytes": rss_bytes(),
        }

    @app.post("/events")
    def event(e: Event) -> dict[str, bool]:
        ts = e.ts if e.ts is not None else now_ms()
        store.append(e.user, e.item, ts)
        log.record(e.user, e.item, ts)
        return {"stored": True}

    @app.get("/recommend")
    def recommend(user: str, k: int = 10, explain: bool = False) -> dict[str, Any]:
        events = store.recent(user)
        now = now_ms()
        if not events:
            return respond(engine.popular(now, k), {}, "popular")
        hits, timings = engine.recommend_timed([i for i, _ in events], now, events[-1][1], k, explain)
        return respond(hits, timings, "two_stage")

    @app.post("/recommend")
    def recommend_history(q: Query) -> dict[str, Any]:
        hits, timings = engine.recommend_timed(q.history, now_ms(), None, q.k, q.explain)
        return respond(hits, timings, "two_stage")

    return app


def from_environment() -> FastAPI:
    """Settings from the environment: NEXTPLAY_ARTIFACTS (folder), NEXTPLAY_SYNTHETIC_ITEMS (build random
    artifacts of this size first), NEXTPLAY_INDEX (exact or hnsw), NEXTPLAY_RUNTIME (onnx, the default, or
    torch), REDIS_URL, DATABASE_URL
    (event log and catalogue in Postgres; without it the catalogue is SQLite at NEXTPLAY_CATALOG_DB, by default in the
    artifacts folder)."""
    from nextplay.serving import artifacts

    folder = Path(os.environ.get("NEXTPLAY_ARTIFACTS", "artifacts"))
    if "NEXTPLAY_SYNTHETIC_ITEMS" in os.environ and not (folder / "meta.json").exists():
        artifacts.synthetic(folder, int(os.environ["NEXTPLAY_SYNTHETIC_ITEMS"]))
    engine = artifacts.load(
        folder, os.environ.get("NEXTPLAY_INDEX", "exact"), os.environ.get("NEXTPLAY_RUNTIME", "onnx")
    )
    store: HistoryStore | None = None
    log: EventLog | None = None
    if url := os.environ.get("REDIS_URL"):
        import redis

        from nextplay.serving.store import RedisStore

        store = RedisStore(redis.Redis.from_url(url))
    if url := os.environ.get("DATABASE_URL"):
        from nextplay.serving.store import PostgresLog

        log = PostgresLog(url)
        cat: Catalog = catalogs.PostgresCatalog(url)
    else:
        cat = catalogs.SqliteCatalog(os.environ.get("NEXTPLAY_CATALOG_DB", str(folder / "catalog.sqlite")))
    if (
        cat.count() == 0
    ):  # first start: fill it from the artifacts' titles, or with placeholder titles for synthetic ones
        if (folder / catalogs.TITLES_FILE).exists():
            cat.load(catalogs.read_titles(folder / catalogs.TITLES_FILE))
        elif "NEXTPLAY_SYNTHETIC_ITEMS" in os.environ:
            cat.load(catalogs.synthetic_titles(len(engine.table.count)))
    return create_app(engine, store, log, cat)
