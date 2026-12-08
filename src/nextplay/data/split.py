"""Global time split, chosen by a fixed rule before any model is trained.

Windows, oldest first: train | validation | test | holdout. All three evaluation windows have the same length W,
the smallest of `Rule.window_months` for which every evaluation window has enough evaluable events and enough
cold-item events to give usable confidence intervals. A final, partly crawled month is dropped.

An event (user, item, t) is *evaluable* if the user has at least one earlier event. Its *history* is every event of
that user strictly before t. An item is *cold* in a window if it has no events before the window starts. The k-core
filter that densifies training data sees the training window only.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import polars as pl

WINDOWS = {0: "train", 1: "val", 2: "test", 3: "holdout"}


@dataclass(frozen=True)
class Rule:
    window_months: tuple[int, ...] = (3, 4, 6)
    min_eval_events: int = 20_000
    min_cold_events: int = 1_000
    partial_month_ratio: float = 0.5
    k_core: int = 5


@dataclass(frozen=True)
class Split:
    t1: int  # validation starts (ms)
    t2: int  # test starts
    t3: int  # holdout starts
    end: int  # exclusive end of the data used
    months: int
    satisfied: bool
    dropped_partial_month: bool

    def bounds(self) -> dict[int, tuple[int | None, int]]:
        return {0: (None, self.t1), 1: (self.t1, self.t2), 2: (self.t2, self.t3), 3: (self.t3, self.end)}

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = asdict(self)
        for key in ("t1", "t2", "t3", "end"):
            out[key + "_date"] = iso(getattr(self, key))
        return out


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d")


def month_start(ms: int) -> datetime:
    d = datetime.fromtimestamp(ms / 1000, UTC)
    return datetime(d.year, d.month, 1, tzinfo=UTC)


def add_months(d: datetime, n: int) -> datetime:
    m = d.year * 12 + d.month - 1 + n
    return datetime(m // 12, m % 12 + 1, 1, tzinfo=UTC)


def to_ms(d: datetime) -> int:
    return int(d.timestamp() * 1000)


def prepare(
    reviews: pl.DataFrame, meta: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """Keep catalogue items (non-empty title) and their reviews, drop repeat (user, item) pairs (first one stays),
    and give users and items dense integer ids in sorted order. Returns events, items, users and counts."""
    items = meta.filter(pl.col("title").str.len_chars() > 0).sort("item_id")
    items = items.with_row_index("item").with_columns(pl.col("item").cast(pl.Int32))
    known = reviews.join(items.select("item_id", "item"), on="item_id", how="inner")
    deduped = known.sort("user_id", "item_id", "ts").unique(["user_id", "item_id"], keep="first", maintain_order=True)
    users = deduped.select("user_id").unique().sort("user_id").with_row_index("user")
    users = users.with_columns(pl.col("user").cast(pl.Int32))
    events = (
        deduped.join(users, on="user_id").select("user", "item", "ts", "rating", "verified").sort("ts", "user", "item")
    )
    counts = {
        "reviews_read": reviews.height,
        "meta_items_read": meta.height,
        "catalog_items": items.height,
        "reviews_of_items_without_metadata": reviews.height - known.height,
        "repeat_pairs_removed": known.height - deduped.height,
    }
    return events, items, users, counts


def annotate(events: pl.DataFrame) -> pl.DataFrame:
    """Add `prior` (the user's events strictly before this one) and `first_ts` (the item's first event)."""
    return events.with_columns(
        (pl.col("ts").rank("min").over("user").cast(pl.Int32) - 1).alias("prior"),
        pl.col("ts").min().over("item").alias("first_ts"),
    )


def monthly_counts(events: pl.DataFrame) -> list[tuple[str, int]]:
    month = pl.from_epoch("ts", time_unit="ms").dt.strftime("%Y-%m").alias("month")
    table = events.select(month).group_by("month").len().sort("month")
    return list(zip(table["month"].to_list(), table["len"].to_list(), strict=True))


def window_stats(events: pl.DataFrame, start: int, stop: int) -> dict[str, int]:
    w = events.filter((pl.col("ts") >= start) & (pl.col("ts") < stop))
    evaluable = w.filter(pl.col("prior") >= 1)
    cold = evaluable.filter(pl.col("first_ts") >= start)
    return {
        "events": w.height,
        "users": w["user"].n_unique(),
        "evaluable_events": evaluable.height,
        "evaluable_users": evaluable["user"].n_unique(),
        "cold_evaluable_events": cold.height,
    }


def choose_windows(events: pl.DataFrame, rule: Rule) -> tuple[Split, list[dict[str, Any]]]:
    """Apply the rule. Returns the split and the statistics of every window length tried."""
    months = monthly_counts(events)
    previous = [n for _, n in months[-13:-1]]
    partial = bool(previous) and months[-1][1] < rule.partial_month_ratio * statistics.median(previous)
    last = month_start(int(events["ts"].max()))  # type: ignore[arg-type]
    end = last if partial else add_months(last, 1)
    tried: list[dict[str, Any]] = []
    for w in rule.window_months:
        t3, t2, t1 = add_months(end, -w), add_months(end, -2 * w), add_months(end, -3 * w)
        bounds = [(to_ms(t1), to_ms(t2)), (to_ms(t2), to_ms(t3)), (to_ms(t3), to_ms(end))]
        stats = [window_stats(events, a, b) for a, b in bounds]
        ok = all(
            s["evaluable_events"] >= rule.min_eval_events and s["cold_evaluable_events"] >= rule.min_cold_events
            for s in stats
        )
        tried.append({"months": w, "ok": ok, "val": stats[0], "test": stats[1], "holdout": stats[2]})
        if ok:
            return Split(to_ms(t1), to_ms(t2), to_ms(t3), to_ms(end), w, True, partial), tried
    w = rule.window_months[-1]
    t3, t2, t1 = add_months(end, -w), add_months(end, -2 * w), add_months(end, -3 * w)
    return Split(to_ms(t1), to_ms(t2), to_ms(t3), to_ms(end), w, False, partial), tried


def assign_windows(events: pl.DataFrame, split: Split) -> pl.DataFrame:
    """Label each event's window and drop events at or after `split.end`."""
    window = (
        pl.when(pl.col("ts") < split.t1)
        .then(0)
        .when(pl.col("ts") < split.t2)
        .then(1)
        .when(pl.col("ts") < split.t3)
        .then(2)
        .otherwise(3)
        .cast(pl.Int8)
        .alias("window")
    )
    return events.filter(pl.col("ts") < split.end).with_columns(window)


def kcore(pairs: pl.DataFrame, k: int) -> pl.DataFrame:
    """Repeatedly drop users and items with fewer than k interactions until none are left to drop."""
    while True:
        n = pairs.height
        pairs = pairs.filter(pl.len().over("user") >= k).filter(pl.len().over("item") >= k)
        if pairs.height == n:
            return pairs


def mark_core(events: pl.DataFrame, k: int) -> pl.DataFrame:
    """Add `in_core`: the event belongs to the k-core of the training window."""
    core = kcore(events.filter(pl.col("window") == 0).select("user", "item"), k)
    core = core.with_columns(pl.lit(True).alias("in_core"))
    return events.join(core, on=["user", "item"], how="left").with_columns(pl.col("in_core").fill_null(False))


def add_availability(items: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """An item joins the catalogue at its listing or release date, or at its first event if it has no date."""
    first = events.group_by("item").agg(pl.col("ts").min().alias("first_ts"))
    items = items.join(first, on="item", how="left")
    return items.with_columns(
        pl.min_horizontal("listed_at", "first_ts").alias("available_at"),
        pl.when(
            pl.col("listed_at").is_not_null()
            & (pl.col("first_ts").is_null() | (pl.col("listed_at") <= pl.col("first_ts")))
        )
        .then(pl.lit("listed"))
        .when(pl.col("first_ts").is_not_null())
        .then(pl.lit("first_event"))
        .otherwise(None)
        .alias("date_source"),
    ).drop("first_ts")
