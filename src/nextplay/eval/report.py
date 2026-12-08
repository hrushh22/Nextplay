"""Turn ranks into a system's summary: per-user means with confidence intervals, by slice, and paired differences."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from nextplay.eval.metrics import METRICS, Floats, per_event, per_user, slice_masks
from nextplay.eval.protocol import EvalSet, Ints, Scores
from nextplay.eval.stats import bootstrap_means, interval, p_value


def ranks_table(es: EvalSet, scores: Scores) -> pl.DataFrame:
    """What is stored per event: no item ids and no review data, only what is needed to recompute every metric."""
    return pl.DataFrame({"user": es.users, "prior": es.prior, "cold": es.cold, "rank": scores.rank})


def slice_values(ranks: pl.DataFrame, light_max: int, heavy_min: int) -> dict[str, tuple[Ints, Floats, int]]:
    """slice -> (user ids, per-user metric means, number of events)."""
    users = ranks["user"].to_numpy()
    values = per_event(ranks["rank"].to_numpy())
    masks = slice_masks(ranks["prior"].to_numpy(), ranks["cold"].to_numpy(), light_max, heavy_min)
    out = {}
    for name, mask in masks.items():
        ids, means = per_user(users[mask], values[mask])
        out[name] = (ids, means, int(mask.sum()))
    return out


def summarize(ranks: pl.DataFrame, light_max: int, heavy_min: int, resamples: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (ids, means, events) in slice_values(ranks, light_max, heavy_min).items():
        if not len(ids):
            continue
        boot = bootstrap_means(means, resamples)
        entry: dict[str, Any] = {"users": len(ids), "events": events, "metrics": {}}
        for j, metric in enumerate(METRICS):
            lo, hi = interval(boot[:, j])
            entry["metrics"][metric] = {"mean": float(means[:, j].mean()), "lo": lo, "hi": hi}
        out[name] = entry
    return out


def compare(a: pl.DataFrame, b: pl.DataFrame, light_max: int, heavy_min: int, resamples: int) -> dict[str, Any]:
    """Paired per-user differences A - B for two systems scored on the same events."""
    out: dict[str, Any] = {}
    left, right = slice_values(a, light_max, heavy_min), slice_values(b, light_max, heavy_min)
    for name, (ids, means, _) in left.items():
        if not len(ids):
            continue
        other_ids, other, _ = right[name]
        assert np.array_equal(ids, other_ids), "systems were scored on different events"
        diff = means - other
        boot = bootstrap_means(diff, resamples)
        out[name] = {
            metric: {
                "diff": float(diff[:, j].mean()),
                "lo": interval(boot[:, j])[0],
                "hi": interval(boot[:, j])[1],
                "p": p_value(boot[:, j]),
            }
            for j, metric in enumerate(METRICS)
        }
    return out


def write_ranks(path: Path, ranks: pl.DataFrame) -> None:
    ranks.write_parquet(path, compression="zstd")
