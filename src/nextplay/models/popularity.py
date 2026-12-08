"""Recommend the most popular items before the cutoff, over all time or a recent window."""

from __future__ import annotations

from collections.abc import Sequence

from nextplay.eval.protocol import Data, EvalSet, Ints, K, Recommender, popularity_order

DAY_MS = 86_400_000


def fit(data: Data, cutoff: int, days: int | None) -> Recommender:
    since = None if days is None else cutoff - days * DAY_MS
    order = popularity_order(data, cutoff, since)

    def recommend(es: EvalSet, index: Ints) -> Sequence[Ints]:
        return [order[: K + int(es.data.prior[es.rows[i]])] for i in index]

    return recommend
