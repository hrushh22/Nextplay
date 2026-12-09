"""The pre-registered evaluation protocol.

For every evaluable event in a window: the history is the user's events strictly before it; a system proposes an
ordered list; items already in the history or not yet in the catalogue at that time are removed; short lists are
filled from a popularity order. The rank of the true item in the final list is what gets scored.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

K = 100
Ints = NDArray[np.int64]
Recommender = Callable[["EvalSet", Ints], Sequence[Ints]]
"""(eval set, event indices) -> one ordered candidate array per event."""


@dataclass
class Data:
    user: Ints  # all events, sorted by (user, ts)
    item: Ints
    ts: Ints
    window: Ints
    prior: Ints
    first_ts: Ints  # first event of the event's item
    in_core: NDArray[np.bool_]
    user_start: Ints  # first row of each user
    available_at: Ints  # per item; never-available items get int64 max
    bounds: dict[int, tuple[int, int]]  # window -> (start, end) in ms

    @property
    def n_items(self) -> int:
        return len(self.available_at)

    @property
    def n_users(self) -> int:
        return len(self.user_start)


def build_data(events: pl.DataFrame, items: pl.DataFrame, bounds: dict[int, tuple[int, int]]) -> Data:
    events = events.sort("user", "ts", "item")
    items = items.sort("item")
    user = events["user"].to_numpy().astype(np.int64)
    n_users = int(user.max()) + 1
    return Data(
        user=user,
        item=events["item"].to_numpy().astype(np.int64),
        ts=events["ts"].to_numpy().astype(np.int64),
        window=events["window"].to_numpy().astype(np.int64),
        prior=events["prior"].to_numpy().astype(np.int64),
        first_ts=events["first_ts"].to_numpy().astype(np.int64),
        in_core=events["in_core"].to_numpy(),
        user_start=np.searchsorted(user, np.arange(n_users)).astype(np.int64),
        available_at=items["available_at"].fill_null(np.iinfo(np.int64).max).to_numpy().astype(np.int64),
        bounds=bounds,
    )


def load_data(folder: Path, split: dict[str, int]) -> Data:
    bounds = {1: (split["t1"], split["t2"]), 2: (split["t2"], split["t3"]), 3: (split["t3"], split["end"])}
    return build_data(pl.read_parquet(folder / "events.parquet"), pl.read_parquet(folder / "items.parquet"), bounds)


@dataclass
class EvalSet:
    data: Data
    window: int
    rows: Ints  # evaluable events of the window (indices into data)

    @property
    def cutoff(self) -> int:
        """Models may fit only on events before this time."""
        return self.data.bounds[self.window][0]

    def history(self, i: int) -> Ints:
        """Items of the i-th event's user, strictly before the event, oldest first."""
        row = self.rows[i]
        start = self.data.user_start[self.data.user[row]]
        return self.data.item[start : start + self.data.prior[row]]

    def subset(self, n: int, seed: int = 0) -> EvalSet:
        """A fixed random sample of events, used only to tune settings cheaply."""
        if n >= len(self.rows):
            return self
        rows = np.sort(np.random.default_rng(seed).choice(self.rows, n, replace=False))
        return EvalSet(self.data, self.window, rows)

    @property
    def users(self) -> Ints:
        return self.data.user[self.rows]

    @property
    def prior(self) -> Ints:
        return self.data.prior[self.rows]

    @property
    def targets(self) -> Ints:
        return self.data.item[self.rows]

    @property
    def cold(self) -> NDArray[np.bool_]:
        return self.data.first_ts[self.rows] >= self.cutoff


def eval_set(data: Data, window: int) -> EvalSet:
    return EvalSet(data, window, np.flatnonzero((data.window == window) & (data.prior >= 1)))


def all_catalogue(es: EvalSet) -> EvalSet:
    """The same events (same rows, same order) with every catalogue item allowed at every event: sensitivity S1."""
    return EvalSet(replace(es.data, available_at=np.zeros_like(es.data.available_at)), es.window, es.rows)


def popularity_order(data: Data, cutoff: int, since: int | None = None) -> Ints:
    """Items with at least one event in [since, cutoff), most events first (ties by item id)."""
    mask = data.ts < cutoff
    if since is not None:
        mask &= data.ts >= since
    counts = np.bincount(data.item[mask], minlength=data.n_items)
    order = np.argsort(-counts, kind="stable")
    return order[: int((counts > 0).sum())].astype(np.int64)


def finalize(candidates: Ints, history: Ints, ts: int, available_at: Ints, backfill: Ints, k: int = K) -> Ints:
    """Drop seen and not-yet-available items, fill from `backfill`, cut to k."""

    def allowed(items: Ints) -> Ints:
        keep = available_at[items] <= ts
        if len(history):
            keep &= ~np.isin(items, history)
        return items[keep]

    out = allowed(candidates)[:k]
    if len(out) < k:
        extra = allowed(backfill[: 4 * k + len(history) + len(out)])
        extra = extra[~np.isin(extra, out)]
        out = np.concatenate([out, extra[: k - len(out)]])
    return out


@dataclass
class Scores:
    rank: Ints  # 0-based rank of the target, -1 if not in the list
    coverage_at_10: float  # distinct items in any top 10 / catalogue size at the window's end


def evaluate(recommend: Recommender, es: EvalSet, backfill: Ints, batch: int = 1024) -> Scores:
    data = es.data
    rank = np.full(len(es.rows), -1, dtype=np.int64)
    shown = np.zeros(data.n_items, bool)
    for start in range(0, len(es.rows), batch):
        index = np.arange(start, min(start + batch, len(es.rows)))
        for i, candidates in zip(index, recommend(es, index), strict=True):
            row = es.rows[i]
            top = finalize(candidates, es.history(int(i)), int(data.ts[row]), data.available_at, backfill)
            shown[top[:10]] = True
            hit = np.flatnonzero(top == data.item[row])
            if len(hit):
                rank[i] = hit[0]
    catalogue = int((data.available_at < data.bounds[es.window][1]).sum())
    return Scores(rank, float(shown.sum()) / max(catalogue, 1))
