import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_data import SMALL, pipeline, synthetic

from nextplay.baselines import run
from nextplay.eval.metrics import METRICS, per_event, per_user
from nextplay.eval.protocol import Data, build_data, eval_set, finalize, popularity_order
from nextplay.eval.stats import bootstrap_means, holm, interval, p_value, verdict
from nextplay.models import covis


def ints(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def make_data() -> Data:
    reviews, metas = synthetic(n_users=400)
    events, items, split = pipeline(reviews, metas, SMALL)
    bounds = {1: (split.t1, split.t2), 2: (split.t2, split.t3), 3: (split.t3, split.end)}
    from nextplay.data.split import annotate

    return build_data(annotate(events.drop("prior", "first_ts")), items, bounds)


def test_metrics_by_hand() -> None:
    values = per_event(ints(0, 2, 60, -1))
    got = dict(zip(METRICS, values.T, strict=True))
    assert got["ndcg@10"].tolist() == [1.0, 0.5, 0.0, 0.0]  # rank 2 (third place): 1 / log2(4)
    assert got["hit@10"].tolist() == [1, 1, 0, 0]
    assert got["recall@50"].tolist() == [1, 1, 0, 0]
    assert got["recall@100"].tolist() == [1, 1, 1, 0]
    assert got["mrr@100"] == pytest.approx([1.0, 1 / 3, 1 / 61, 0.0])


def test_users_weigh_equally() -> None:
    ids, means = per_user(ints(7, 7, 7, 3), np.array([[1.0], [1.0], [0.0], [0.0]]))
    assert ids.tolist() == [3, 7]
    assert means[:, 0].tolist() == [0.0, pytest.approx(2 / 3)]


def test_bootstrap_interval_covers_the_mean_and_is_repeatable() -> None:
    values = np.random.default_rng(1).normal(0.3, 1.0, 500)
    boot = bootstrap_means(values, resamples=500)[:, 0]
    lo, hi = interval(boot)
    assert lo < values.mean() < hi
    assert p_value(boot) < 0.01
    assert np.array_equal(boot, bootstrap_means(values, resamples=500)[:, 0])


def test_holm_and_verdicts() -> None:
    assert holm([0.01, 0.04]) == [True, True]
    assert holm([0.03, 0.04]) == [False, False]  # the smaller one must clear alpha / 2
    assert holm([0.001, 0.2]) == [True, False]
    tight = np.random.default_rng(0).normal(0.0, 0.001, 1000)
    assert verdict(tight, 0.0, False, margin=0.01) == "matches"
    assert verdict(tight, 0.0, False, margin=0.0001) == "inconclusive"
    assert verdict(tight + 1, 1.0, True, margin=0.01) == "beats"
    assert verdict(tight - 1, -1.0, True, margin=0.01) == "loses"


def test_finalize_removes_seen_and_unavailable_then_backfills() -> None:
    available_at = ints(0, 0, 100, 0, 0)
    out = finalize(ints(2, 1, 3), history=ints(1), ts=50, available_at=available_at, backfill=ints(3, 4, 0, 2), k=4)
    assert out.tolist() == [3, 4, 0]  # 2 not yet available, 1 seen, 3 not repeated by the backfill


def test_popularity_uses_only_events_before_the_cutoff() -> None:
    events = pl.DataFrame(
        {"user": [0, 1, 2, 3], "item": [0, 1, 1, 2], "ts": [1, 2, 50, 60], "window": [0, 0, 1, 1]}
    ).with_columns(pl.lit(0).alias("prior"), pl.col("ts").alias("first_ts"), pl.lit(True).alias("in_core"))
    items = pl.DataFrame({"item": [0, 1, 2], "available_at": [0, 0, 0]})
    data = build_data(events, items, {1: (10, 100)})
    assert popularity_order(data, 10).tolist() == [0, 1]


def test_history_and_cold_flags() -> None:
    es = eval_set(make_data(), 1)
    data = es.data
    assert len(es.rows) and (es.prior >= 1).all()
    for i in range(0, len(es.rows), 7):
        row = es.rows[i]
        h = es.history(i)
        assert len(h) == data.prior[row] and data.item[row] not in h
        start = data.user_start[data.user[row]]
        assert (data.ts[start : start + len(h)] < data.ts[row]).all()
    assert (data.first_ts[es.rows][es.cold] >= es.cutoff).all()


def test_covisitation_ignores_the_future() -> None:
    data = make_data()
    cutoff = data.bounds[1][0]
    full = covis.similarity(data, cutoff, 0.5, 20)
    data.item[data.ts >= cutoff] = 0  # rewriting the future changes nothing
    assert (covis.similarity(data, cutoff, 0.5, 20) != full).nnz == 0


@pytest.mark.parametrize(
    "systems", [["popularity", "covisitation"], ["popularity", "bpr"]], ids=["covisitation", "bpr"]
)
def test_baselines_end_to_end(tmp_path: Path, systems: list[str]) -> None:
    if "bpr" in systems and find_spec("implicit") is None:
        pytest.skip("implicit is not installed")
    run(make_data(), tmp_path, 1, systems, tune_events=60, resamples=200, meta={"code_commit": "test"})
    summary = json.loads((tmp_path / f"summary_{systems[1]}.json").read_text())
    metrics = summary["slices"]["all"]["metrics"]
    assert 0 < metrics["recall@100"]["mean"] <= 1
    assert summary["slices"]["cold"]["metrics"]["recall@100"]["mean"] >= 0
    ranks = pl.read_parquet(tmp_path / f"ranks_{systems[1]}.parquet")
    assert set(ranks.columns) == {"user", "prior", "cold", "rank"}
    assert f"{systems[1]} - popularity" in json.loads((tmp_path / "differences.json").read_text())


def test_bpr_vector_layout() -> None:
    """The cold-user fallback relies on `implicit` keeping a constant 1 in the users' last column (item bias)."""
    pytest.importorskip("implicit")
    from nextplay.models import bpr

    data = make_data()
    users, items, _, _ = bpr.train(data, data.bounds[1][0], data.ts >= 0, factors=8, reg=0.01, iterations=2)
    assert users.shape[1] == items.shape[1] == 9
    assert np.allclose(users[:, -1], 1.0)
