"""Leakage and integrity checks. The data job fails if any check fails, so bad data never reaches a model."""

from __future__ import annotations

from typing import Any

import polars as pl

from nextplay.data.parse import BANNED_META_FIELDS
from nextplay.data.split import Rule, Split, kcore


def run_checks(events: pl.DataFrame, items: pl.DataFrame, split: Split, rule: Rule) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}

    def record(name: str, passed: bool, **detail: Any) -> None:
        results[name] = {"passed": bool(passed), **detail}

    record("windows_ordered", split.t1 < split.t2 < split.t3 < split.end)
    record("eval_windows_large_enough", split.satisfied, months=split.months)

    violations = 0
    for window, (lo, hi) in split.bounds().items():
        outside = pl.col("ts") >= hi
        if lo is not None:
            outside = outside | (pl.col("ts") < lo)
        violations += events.filter((pl.col("window") == window) & outside).height
    record("events_inside_their_window", violations == 0, violations=violations)

    duplicates = int(events.select("user", "item").is_duplicated().sum())
    record("no_repeat_pairs", duplicates == 0, violations=duplicates)

    core = events.filter(pl.col("in_core")).select("user", "item")
    outside_train = events.filter(pl.col("in_core") & (pl.col("window") != 0)).height
    recomputed = kcore(events.filter(pl.col("window") == 0).select("user", "item"), rule.k_core)
    same = recomputed.height == core.height and recomputed.join(core, on=["user", "item"], how="anti").height == 0
    record("kcore_uses_train_window_only", outside_train == 0 and same, core_events_outside_train=outside_train)

    # `prior` recomputed a second way: cumulative counts of the user's distinct earlier timestamps
    per_ts = events.group_by("user", "ts").len().sort("user", "ts")
    per_ts = per_ts.with_columns((pl.col("len").cum_sum().over("user") - pl.col("len")).alias("expected"))
    joined = events.join(per_ts.select("user", "ts", "expected"), on=["user", "ts"])
    mismatched = joined.filter(pl.col("prior") != pl.col("expected")).height
    record("history_strictly_before_event", mismatched == 0, violations=mismatched)

    banned = sorted(set(items.columns) & BANNED_META_FIELDS)
    record("crawl_time_fields_absent", not banned, present=banned)

    available = events.join(items.select("item", "available_at"), on="item", how="left")
    unavailable = available.filter(pl.col("available_at").is_null() | (pl.col("available_at") > pl.col("ts"))).height
    record("targets_in_catalog_at_event_time", unavailable == 0, violations=unavailable)

    untitled = items.filter(pl.col("title").str.len_chars() == 0).height
    record("catalog_items_have_titles", untitled == 0, violations=untitled)
    return results
