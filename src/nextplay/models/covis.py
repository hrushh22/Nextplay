"""Item-to-item co-visitation: items reviewed by the same users, scored from the user's recent history."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse

from nextplay.eval.protocol import Data, EvalSet, Ints, K, Recommender


def similarity(
    data: Data, cutoff: int, alpha: float, neighbours: int, since: int | None = None, per_user: int = 50
) -> sparse.csr_matrix:
    """c_ij / (n_i^alpha * n_j^(1 - alpha)) over users' last `per_user` items in [since, cutoff), top neighbours."""
    before = data.ts < cutoff
    if since is not None:
        before &= data.ts >= since
    user, item = data.user[before], data.item[before]  # already sorted by (user, ts)
    counts = np.bincount(user, minlength=data.n_users)
    ends = np.cumsum(counts)
    recent = ends[user] - np.arange(len(user)) <= per_user
    user, item = user[recent], item[recent]
    x = sparse.csr_matrix((np.ones(len(user), np.float32), (user, item)), shape=(data.n_users, data.n_items))
    co = (x.T @ x).tocsr()
    n = np.maximum(co.diagonal(), 1.0)
    co.setdiag(0)
    co.eliminate_zeros()
    co = sparse.diags(n**-alpha) @ co @ sparse.diags(n ** -(1 - alpha))
    return top_per_row(co.tocsr(), neighbours)


def top_per_row(m: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    keep = np.ones(m.nnz, bool)
    for row in np.flatnonzero(np.diff(m.indptr) > k):
        a, b = m.indptr[row], m.indptr[row + 1]
        drop = np.argpartition(m.data[a:b], -k)[:-k]
        keep[a + drop] = False
    rows = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    return sparse.csr_matrix((m.data[keep], (rows[keep], m.indices[keep])), shape=m.shape)


def fit(sim: sparse.csr_matrix, history_length: int, decay: float) -> Recommender:
    def recommend(es: EvalSet, index: Ints) -> Sequence[Ints]:
        rows, cols, weights = [], [], []
        for r, i in enumerate(index):
            h = es.history(i)[-history_length:]
            rows.append(np.full(len(h), r))
            cols.append(h)
            weights.append(decay ** np.arange(len(h) - 1, -1, -1))  # newest item weighs 1
        shape = (len(index), es.data.n_items)
        hist = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=shape)
        scores = (hist @ sim).tocsr()
        out = []
        for r, i in enumerate(index):
            a, b = scores.indptr[r], scores.indptr[r + 1]
            items, values = scores.indices[a:b], scores.data[a:b]
            need = K + len(es.history(i))
            if len(items) > need:
                part = np.argpartition(-values, need)[:need]
                items, values = items[part], values[part]
            out.append(items[np.lexsort((items, -values))].astype(np.int64))
        return out

    return recommend
