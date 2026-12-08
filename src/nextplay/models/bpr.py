"""Matrix factorisation with the BPR loss (the `implicit` library).

Users seen in training use their learned vector. Users who first appear later are represented by the mean vector of
the items in their history, and users with no trained item fall back to popularity.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from nextplay.eval.protocol import Data, EvalSet, Ints, K, Recommender

Floats32 = NDArray[np.float32]


def train(
    data: Data, cutoff: int, rows_mask: NDArray[np.bool_], factors: int, reg: float, iterations: int, seed: int = 0
) -> tuple[Floats32, Floats32, Ints, Ints]:
    """Returns (user vectors, item vectors, trained user ids, trained item ids)."""
    from implicit.cpu.bpr import BayesianPersonalizedRanking

    mask = rows_mask & (data.ts < cutoff)
    users, u = np.unique(data.user[mask], return_inverse=True)
    items, i = np.unique(data.item[mask], return_inverse=True)
    x = sparse.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(len(users), len(items)))
    model = BayesianPersonalizedRanking(
        factors=factors, regularization=reg, iterations=iterations, learning_rate=0.05, random_state=seed
    )
    model.fit(x, show_progress=False)
    return np.asarray(model.user_factors), np.asarray(model.item_factors), users, items


def fit(user_vectors: Floats32, item_vectors: Floats32, users: Ints, items: Ints, data: Data) -> Recommender:
    # implicit appends a bias column to the item vectors and a constant 1 to the user vectors
    width = item_vectors.shape[1]
    user_row = np.full(data.n_users, -1, np.int64)
    user_row[users] = np.arange(len(users))
    item_row = np.full(data.n_items, -1, np.int64)
    item_row[items] = np.arange(len(items))

    def vector(es: EvalSet, i: int) -> Floats32 | None:
        row = user_row[es.data.user[es.rows[i]]]
        if row >= 0:
            return np.asarray(user_vectors[row], np.float32)
        known = item_row[es.history(i)]
        known = known[known >= 0]
        if not len(known):
            return None
        mean = item_vectors[known].mean(axis=0).astype(np.float32)
        mean[width - 1] = 1.0  # the item-bias dimension
        return np.asarray(mean, np.float32)

    def recommend(es: EvalSet, index: Ints) -> Sequence[Ints]:
        vectors = [vector(es, i) for i in index]
        scored = [r for r, v in enumerate(vectors) if v is not None]
        out: list[Ints] = [np.empty(0, np.int64) for _ in index]
        if not scored:
            return out
        scores = np.stack([v for v in vectors if v is not None]) @ item_vectors.T
        for line, r in zip(scores, scored, strict=True):
            need = min(K + len(es.history(index[r])), len(items) - 1)
            part = np.argpartition(-line, need)[:need]
            out[r] = items[part[np.argsort(-line[part], kind="stable")]]
        return out

    return recommend
