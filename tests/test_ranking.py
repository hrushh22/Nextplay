import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_eval import make_data

torch = pytest.importorskip("torch")

from nextplay import features  # noqa: E402
from nextplay.eval.protocol import eval_set  # noqa: E402
from nextplay.models import dcn, twotower  # noqa: E402
from nextplay.ranking import chosen_retriever, ranker_events, run  # noqa: E402

SMALL = twotower.Config(dim=16, hidden=32, batch=64, uniform_negatives=32, max_epochs=1, train_days=None)


def items_for(n: int) -> pl.DataFrame:
    return pl.DataFrame({"item": range(n), "store": [f"s{i % 3}" for i in range(n)], "categories": ["a"] * n})


def text_for(n: int) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n, 12)).astype(np.float32)


def test_item_statistics_and_features_ignore_the_future() -> None:
    data = make_data()
    cutoff = data.bounds[1][0]
    es = eval_set(data, 1).subset(20)
    items, text = items_for(data.n_items), text_for(data.n_items)
    candidates = np.tile(np.arange(10, dtype=np.int32), (len(es.rows), 1))
    scores = np.zeros_like(candidates, dtype=np.float32)
    before = features.build(es, features.item_table(data, items, text, cutoff), candidates, scores)
    # move every event at or after the cutoff to another item: item statistics must not change, and an event's
    # features may only depend on the user's own earlier events
    changed = make_data()
    later = (changed.ts >= cutoff) & ~np.isin(changed.user, es.users)
    changed.item[later] = 0
    table = features.item_table(changed, items, text, cutoff)
    again = features.build(type(es)(changed, 1, es.rows), table, candidates, scores)
    np.testing.assert_array_equal(before, again)


def test_retrieval_excludes_history_and_unavailable_items() -> None:
    data = make_data()
    es = eval_set(data, 1).subset(30)
    model = twotower.TwoTower(SMALL, twotower.vocabulary(data, es.cutoff, 2), text_for(data.n_items))
    candidates, scores = features.retrieve(model, es, 10)
    for i, row in enumerate(es.rows):
        real = candidates[i][np.isfinite(scores[i])]
        assert not np.isin(real, es.history(i)).any()
        assert (data.available_at[real] <= data.ts[row]).all()
        assert (np.diff(scores[i][np.isfinite(scores[i])]) <= 1e-6).all()


def test_ranker_events_end_at_the_cutoff() -> None:
    data = make_data()
    cutoff = data.bounds[1][0]
    es = ranker_events(data, cutoff, days=90)
    assert es.cutoff == cutoff - 90 * features.DAY_MS
    assert len(es.rows) and (data.ts[es.rows] < cutoff).all() and (data.ts[es.rows] >= es.cutoff).all()


def test_target_ranks_group_auc_and_calibration() -> None:
    logits = np.array([[0.1, 0.9, 0.5], [0.3, 0.2, 0.1]], dtype=np.float32)
    labels = np.array([[False, False, True], [False, False, False]])
    assert dcn.target_ranks(logits, labels).tolist() == [1, -1]
    assert dcn.group_auc(logits, labels) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20_000)
    y = rng.uniform(size=20_000) < p / 4  # over-confident by a factor of four
    fitted = dcn.fit_calibrator(p, y)
    assert (np.diff(fitted(np.sort(p))) >= 0).all()
    assert dcn.calibration_report(fitted(p), y)["ece"] < 0.02 < dcn.calibration_report(p, y)["ece"]


def test_chosen_retriever_reads_the_best_epoch() -> None:
    config = SMALL.to_json()
    epochs = [{"epoch": 0, "recall@100": 0.1}, {"epoch": 1, "recall@100": 0.3}, {"epoch": 2, "recall@100": 0.2}]
    cfg, n = chosen_retriever({"config": config, "tuning": [{"config": config | {"seed": 0}, "epochs": epochs}]})
    assert cfg == SMALL and n == 2


def test_two_stage_run_writes_every_result(tmp_path: Path) -> None:
    data = make_data()
    run(
        data,
        items_for(data.n_items),
        text_for(data.n_items),
        tmp_path,
        SMALL,
        1,
        dcn.Config(max_epochs=2, hidden=(8,)),
        {},
        seeds=(0, 1),
        architectures=((1, (8,)),),
        monitor_events=100,
        train_events=None,
        ranker_days=120,
        n_candidates=20,
        resamples=100,
    )
    for name in ("two_stage", "retrieval_only", "no_retrieval", "no_user"):
        summary = json.loads((tmp_path / f"summary_{name}.json").read_text())
        assert summary["slices"]["all"]["events"] == len(eval_set(data, 1).rows)
    report = json.loads((tmp_path / "ranker.json").read_text())["seeds"][0]
    assert 0 <= report["group_auc"] <= 1 and report["after"]["reliability"]
    assert "two_stage - retrieval_only" in json.loads((tmp_path / "differences_two_stage.json").read_text())
