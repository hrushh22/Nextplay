"""Candidates and features for the ranker.

Everything about an item is computed from events before the retriever's cutoff, and everything about a user from the
events before the one being predicted. The same code runs at ranker training time and at scoring time, with an
earlier cutoff for training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray
from scipy import sparse

from nextplay.eval.protocol import Data, EvalSet, Ints
from nextplay.models import covis, twotower

DAY_MS = 86_400_000
Floats = NDArray[np.float32]

GROUPS: dict[str, tuple[str, ...]] = {
    "retrieval": ("score", "log_rank"),
    "popularity": ("log_count", "log_count_30d", "log_count_7d", "log_age_days", "unseen"),
    "covisitation": ("covis_recent", "covis_newest"),
    "content": ("text_newest", "text_history", "store_newest", "store_share", "category_newest"),
    "user": ("log_history", "log_days_since"),
}
NAMES: tuple[str, ...] = tuple(name for names in GROUPS.values() for name in names)


def codes(values: pl.Series) -> Ints:
    """An integer per distinct non-empty string; -1 for empty."""
    text = values.fill_null("").to_numpy()
    _, inverse = np.unique(text, return_inverse=True)
    return np.where(text == "", -1, inverse).astype(np.int64)


@dataclass
class ItemTable:
    """Per-item inputs, indexed by item id."""

    count: Floats
    count_30d: Floats
    count_7d: Floats
    available_at: Ints
    store: Ints
    category: Ints
    text: Floats  # unit rows
    similar: sparse.csr_matrix


def item_table(data: Data, items: pl.DataFrame, text: Floats, cutoff: int) -> ItemTable:
    def counts(days: int | None) -> Floats:
        mask = data.ts < cutoff
        if days is not None:
            mask &= data.ts >= cutoff - days * DAY_MS
        return np.bincount(data.item[mask], minlength=data.n_items).astype(np.float32)

    items = items.sort("item")
    norm = np.linalg.norm(text, axis=1, keepdims=True)
    return ItemTable(
        count=counts(None),
        count_30d=counts(30),
        count_7d=counts(7),
        available_at=data.available_at,
        store=codes(items["store"]),
        category=codes(items["categories"]),
        text=(text / np.maximum(norm, 1e-12)).astype(np.float32),
        similar=covis.similarity(data, cutoff, alpha=0.5, neighbours=200),
    )


@torch.no_grad()  # type: ignore[untyped-decorator]
def retrieve(model: twotower.TwoTower, es: EvalSet, n: int, chunk: int = 512) -> tuple[NDArray[np.int32], Floats]:
    """The top `n` items per event by two-tower score, among items available at the event's time and not already in
    the user's history. Returns (candidates, scores), best first."""
    model.eval()
    vectors = model.all_items()
    available = torch.from_numpy(es.data.available_at)
    n = min(n, len(available))
    items = np.zeros((len(es.rows), n), np.int32)
    scores = np.zeros((len(es.rows), n), np.float32)
    for start in range(0, len(es.rows), chunk):
        rows = es.rows[start : start + chunk]
        s = model.users(es.data, rows) @ vectors.T
        s.masked_fill_(available.unsqueeze(0) > torch.from_numpy(es.data.ts[rows]).unsqueeze(1), float("-inf"))
        for r in range(len(rows)):
            s[r, torch.from_numpy(es.history(start + r))] = float("-inf")
        top = torch.topk(s, n, dim=1)
        items[start : start + len(rows)] = top.indices.numpy()
        scores[start : start + len(rows)] = top.values.numpy()
    return items, scores


def event_block(
    table: ItemTable, history: Ints, now: int, previous: int, items: NDArray[np.int64], scores: Floats
) -> Floats:
    """Every feature except the two co-visitation ones, for one user's candidates: (candidates, len(NAMES)).
    `history` is the user's earlier items, oldest first; `previous` is the time of their latest event."""
    column = {name: i for i, name in enumerate(NAMES)}
    n = len(items)
    x = np.zeros((n, len(NAMES)), np.float32)
    x[:, column["score"]] = np.where(np.isfinite(scores), scores, -1.0)
    x[:, column["log_rank"]] = np.log1p(np.arange(n, dtype=np.float32))
    x[:, column["log_count"]] = np.log1p(table.count[items])
    x[:, column["log_count_30d"]] = np.log1p(table.count_30d[items])
    x[:, column["log_count_7d"]] = np.log1p(table.count_7d[items])
    x[:, column["unseen"]] = table.count[items] == 0
    x[:, column["log_age_days"]] = np.log1p(np.maximum(now - table.available_at[items], 0) / DAY_MS)
    last, recent = history[-1], history[-20:]
    mean = table.text[recent].mean(axis=0)
    mean /= max(float(np.linalg.norm(mean)), 1e-12)
    vectors = table.text[items]
    x[:, column["text_newest"]] = vectors @ table.text[last]
    x[:, column["text_history"]] = vectors @ mean
    store = table.store[items]
    x[:, column["store_newest"]] = (store == table.store[last]) & (store >= 0)
    x[:, column["store_share"]] = ((store[:, None] == table.store[recent][None, :]) & (store[:, None] >= 0)).mean(
        axis=1
    )
    category = table.category[items]
    x[:, column["category_newest"]] = (category == table.category[last]) & (category >= 0)
    x[:, column["log_history"]] = np.log1p(len(history))
    x[:, column["log_days_since"]] = np.log1p(max(now - previous, 0) / DAY_MS)
    return x


def covisitation(table: ItemTable, histories: list[Ints], items: NDArray[np.int64]) -> Floats:
    """The two co-visitation features for a batch of users: (users, candidates, 2), recent-weighted and newest-only."""
    n = items.shape[1]
    out = np.zeros((len(histories), n, 2), np.float32)
    rows = np.concatenate([np.full(min(len(h), 5), r) for r, h in enumerate(histories)])
    cols = np.concatenate([h[-5:] for h in histories])
    recent = np.concatenate([0.8 ** np.arange(min(len(h), 5) - 1, -1, -1) for h in histories])
    newest = np.concatenate([(np.arange(min(len(h), 5)) == min(len(h), 5) - 1).astype(np.float64) for h in histories])
    pick = (np.repeat(np.arange(len(histories)), n), items.ravel())
    for k, weights in enumerate((recent, newest)):
        h = sparse.csr_matrix((weights, (rows, cols)), shape=(len(histories), table.similar.shape[0]))
        out[..., k] = np.asarray((h @ table.similar).tocsr()[pick]).reshape(len(histories), n)
    return out


def build(es: EvalSet, table: ItemTable, candidates: NDArray[np.int32], scores: Floats, chunk: int = 512) -> Floats:
    """Features of shape (events, candidates, len(NAMES))."""
    data = es.data
    events, n = candidates.shape
    out = np.zeros((events, n, len(NAMES)), np.float32)
    covis_columns = [NAMES.index("covis_recent"), NAMES.index("covis_newest")]
    for start in range(0, events, chunk):
        index = list(range(start, min(start + chunk, events)))
        items = candidates[index].astype(np.int64)
        histories = [es.history(i) for i in index]
        for r, i in enumerate(index):
            row = es.rows[i]
            previous = int(data.ts[data.user_start[data.user[row]] + data.prior[row] - 1])
            out[i] = event_block(table, histories[r], int(data.ts[row]), previous, items[r], scores[i])
        out[np.ix_(index, np.arange(n), covis_columns)] = covisitation(table, histories, items)
    return out
