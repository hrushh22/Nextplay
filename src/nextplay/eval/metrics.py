"""Ranking metrics from the 0-based rank of the single relevant item in a system's list (-1 if it is not there).

Per-event values are averaged per user, and systems are averaged over users, so heavy users do not dominate.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

METRICS = ("ndcg@10", "hit@10", "recall@50", "recall@100", "mrr@100")
Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def per_event(rank: Ints) -> Floats:
    """Shape (events, metrics), in METRICS order."""
    r = np.asarray(rank, dtype=np.int64)
    found = r >= 0
    safe = np.where(found, r, 0)
    top10 = found & (r < 10)
    top100 = found & (r < 100)
    columns = [
        np.where(top10, 1.0 / np.log2(safe + 2.0), 0.0),
        top10.astype(float),
        (found & (r < 50)).astype(float),
        top100.astype(float),
        np.where(top100, 1.0 / (safe + 1.0), 0.0),
    ]
    return np.stack(columns, axis=1)


def per_user(users: Ints, values: Floats) -> tuple[Ints, Floats]:
    """Mean of each user's events. Users come back sorted, so two systems scored on the same events line up."""
    ids, index = np.unique(users, return_inverse=True)
    totals = np.zeros((len(ids), values.shape[1]))
    np.add.at(totals, index, values)
    return ids, totals / np.bincount(index)[:, None]


def slice_masks(prior: Ints, cold: NDArray[np.bool_], light_max: int, heavy_min: int) -> dict[str, NDArray[np.bool_]]:
    return {"all": np.ones(len(prior), bool), "cold": cold, "light": prior <= light_max, "heavy": prior >= heavy_min}
