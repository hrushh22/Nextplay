import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from test_eval import make_data

torch = pytest.importorskip("torch")

from nextplay.eval.protocol import eval_set, popularity_order  # noqa: E402
from nextplay.models import twotower  # noqa: E402
from nextplay.retrieval import pick_dropout, run  # noqa: E402

SMALL = twotower.Config(dim=16, hidden=32, batch=64, uniform_negatives=32, max_epochs=2, train_days=None)


def text_for(n: int) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n, 12)).astype(np.float32)


def test_histories_hold_the_last_items_strictly_before() -> None:
    data = make_data()
    rows = np.flatnonzero(data.prior >= 3)[:20]
    items, segment, position, newest = twotower.histories(data, rows, 3)
    for i, row in enumerate(rows):
        start = data.user_start[data.user[row]]
        expected = data.item[start : start + data.prior[row]][-3:]
        assert items[segment == i].tolist() == expected.tolist()
        assert position[segment == i].tolist() == [2, 1, 0]
        assert items[newest[i]] == expected[-1]


def test_vocabulary_ignores_the_future_and_rare_items() -> None:
    data = make_data()
    cutoff = data.bounds[1][0]
    ids = twotower.vocabulary(data, cutoff, min_count=2)
    counts = np.bincount(data.item[data.ts < cutoff], minlength=data.n_items)
    assert ((ids > 0) == (counts >= 2)).all()
    assert sorted(ids[ids > 0].tolist()) == list(range(1, int((counts >= 2).sum()) + 1))


def test_log_q_mixes_popularity_and_uniform_sampling() -> None:
    data = make_data()
    available = np.zeros(data.n_items, bool)
    available[:4] = True
    q = twotower.candidate_log_q(data, np.array([0, 0, 0, 1]), available, batch=4, uniform=4).exp().numpy()
    assert q[0] == pytest.approx((4 * 0.75 + 4 * 0.25) / 8)
    assert q[1] == pytest.approx((4 * 0.25 + 4 * 0.25) / 8)
    assert q[2] == pytest.approx((4 * 0.25) / 8)


def test_loss_does_not_treat_a_copy_of_the_target_as_a_negative() -> None:
    data = make_data()
    model = twotower.TwoTower(SMALL, twotower.vocabulary(data, data.bounds[1][0], 2), text_for(data.n_items))
    model.eval()
    row = np.flatnonzero(data.prior >= 1)[:1]
    target = torch.tensor([data.item[row[0]]])
    log_q = torch.zeros(data.n_items)
    # one example whose only "negative" is its own target: nothing to compare against, so the loss is zero
    assert twotower.batch_loss(model, data, row, target, log_q).item() == pytest.approx(0.0, abs=1e-6)
    other = torch.tensor([(data.item[row[0]] + 1) % data.n_items])
    assert twotower.batch_loss(model, data, row, other, log_q).item() > 0


def test_user_vector_depends_only_on_its_own_history() -> None:
    data = make_data()
    model = twotower.TwoTower(SMALL, twotower.vocabulary(data, data.bounds[1][0], 2), text_for(data.n_items))
    rows = np.flatnonzero(data.prior >= 1)[:5]
    together = model.users(data, rows)
    alone = torch.cat([model.users(data, rows[i : i + 1]) for i in range(5)])
    assert torch.allclose(together, alone, atol=1e-5)


def test_training_reduces_the_loss() -> None:
    data = make_data()
    es = eval_set(data, 1)
    cfg = twotower.Config(**(SMALL.to_json() | {"max_epochs": 4, "patience": 10}))
    _, log = twotower.train(cfg, data, text_for(data.n_items), es.cutoff, es, popularity_order(data, es.cutoff))
    assert log[-1]["loss"] < log[0]["loss"]


def test_dropout_rule() -> None:
    results = {0.0: (0.100, 0.01), 0.1: (0.099, 0.03), 0.5: (0.080, 0.09)}
    assert pick_dropout(results) == 0.1  # 0.5 has the best cold recall but loses more than 5% overall


def test_retrieval_end_to_end(tmp_path: Path) -> None:
    if find_spec("faiss") is None:
        pytest.skip("faiss is not installed")
    data = make_data()
    es = eval_set(data, 1)
    from nextplay.eval.protocol import evaluate
    from nextplay.eval.report import ranks_table
    from nextplay.models import popularity

    baseline = ranks_table(es, evaluate(popularity.fit(data, es.cutoff, None), es, popularity_order(data, es.cutoff)))
    cfg = twotower.Config(**(SMALL.to_json() | {"max_epochs": 1, "dim": 16}))
    run(data, text_for(data.n_items), tmp_path, cfg, {"popularity": baseline}, 50, 100, {"code_commit": "test"})
    summary = json.loads((tmp_path / "summary_twotower.json").read_text())
    assert summary["seeds"] == [0, 1, 2] and (tmp_path / "ranks_no_logq_s2.parquet").exists()
    assert "twotower - popularity" in json.loads((tmp_path / "differences_twotower.json").read_text())
    report = json.loads((tmp_path / "ann.json").read_text())
    assert report["points"][0][f"recall@{report['k']}"] == 1.0
