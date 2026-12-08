"""Parse Amazon Reviews 2023 JSON lines into tables.

Item metadata was crawled in 2023, after most interactions, so any field that describes the item's state at crawl
time (rating, rating count, price, sales rank) would leak the future into features. Those fields are never read.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import orjson
import polars as pl

BANNED_META_FIELDS = frozenset({"average_rating", "rating_number", "price", "images", "videos", "bought_together"})
# product-details keys that describe the item at crawl time (2023), not at interaction time
BANNED_DETAIL_KEYS = frozenset({"best sellers rank", "customer reviews", "pricing", "is discontinued by manufacturer"})
DATE_KEYS = ("date first available", "release date")
DATE_FORMATS = ("%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%Y-%m-%d", "%m/%d/%Y", "%B %Y")
EARLIEST_DATE_MS = int(datetime(1995, 1, 1, tzinfo=UTC).timestamp() * 1000)
TEXT_LIMIT = 2000

REVIEW_SCHEMA: dict[str, Any] = {
    "user_id": pl.String,
    "item_id": pl.String,
    "ts": pl.Int64,
    "rating": pl.Int8,
    "verified": pl.Boolean,
}
ITEM_SCHEMA: dict[str, Any] = {
    "item_id": pl.String,
    "title": pl.String,
    "store": pl.String,
    "categories": pl.String,
    "text": pl.String,
    "listed_at": pl.Int64,
}


def parse_reviews(raw: Iterable[bytes], chunk_rows: int = 1_000_000) -> pl.DataFrame:
    """One row per review: who, which item (parent ASIN, so colour and size variants merge), when (ms), rating."""
    frames: list[pl.DataFrame] = []
    cols: dict[str, list[Any]] = {name: [] for name in REVIEW_SCHEMA}
    for line in raw:
        if not line.strip():
            continue
        r = orjson.loads(line)
        cols["user_id"].append(r["user_id"])
        cols["item_id"].append(r["parent_asin"])
        cols["ts"].append(int(r["timestamp"]))
        cols["rating"].append(int(r["rating"]))
        cols["verified"].append(bool(r.get("verified_purchase", False)))
        if len(cols["ts"]) >= chunk_rows:
            frames.append(pl.DataFrame(cols, schema=REVIEW_SCHEMA))
            cols = {name: [] for name in REVIEW_SCHEMA}
    frames.append(pl.DataFrame(cols, schema=REVIEW_SCHEMA))
    return pl.concat(frames, rechunk=True)


def parse_date(value: object) -> int | None:
    """Milliseconds since epoch (UTC) for the date formats seen in Amazon product details, else None."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    for fmt in DATE_FORMATS:
        try:
            ms = int(datetime.strptime(text, fmt).replace(tzinfo=UTC).timestamp() * 1000)
        except ValueError:
            continue
        return ms if ms >= EARLIEST_DATE_MS else None
    return None


def listed_at(details: dict[str, Any]) -> int | None:
    """Earliest valid listing or release date in the product details."""
    dates = [parse_date(v) for k, v in details.items() if k.strip().lower() in DATE_KEYS]
    valid = [d for d in dates if d is not None]
    return min(valid) if valid else None


def _strings(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if v and str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def item_text(title: str, store: str, categories: list[str], features: list[str], description: list[str]) -> str:
    """The text an item encoder sees. Built only from fields that describe the product itself."""
    parts = [title]
    if store:
        parts.append(f"Store: {store}")
    if categories:
        parts.append("Categories: " + " > ".join(categories))
    if features:
        parts.append("Features: " + " ".join(features))
    if description:
        parts.append("Description: " + " ".join(description))
    return " | ".join(parts)[:TEXT_LIMIT]


def parse_meta(raw: Iterable[bytes]) -> tuple[pl.DataFrame, Counter[str]]:
    """Item table, plus how often each product-details key occurs (reported in the data card)."""
    cols: dict[str, list[Any]] = {name: [] for name in ITEM_SCHEMA}
    seen: set[str] = set()
    detail_keys: Counter[str] = Counter()
    for line in raw:
        if not line.strip():
            continue
        r = orjson.loads(line)
        item = r.get("parent_asin")
        if not item or item in seen:
            continue
        seen.add(item)
        details = r.get("details") or {}
        if isinstance(details, str):
            details = json.loads(details) if details.strip() else {}
        detail_keys.update(details.keys())
        title = (r.get("title") or "").strip()
        store = (r.get("store") or "").strip()
        categories = _strings(r.get("categories"))
        cols["item_id"].append(item)
        cols["title"].append(title)
        cols["store"].append(store)
        cols["categories"].append(" > ".join(categories))
        cols["text"].append(
            item_text(title, store, categories, _strings(r.get("features")), _strings(r.get("description")))
        )
        cols["listed_at"].append(listed_at(details))
    return pl.DataFrame(cols, schema=ITEM_SCHEMA), detail_keys
