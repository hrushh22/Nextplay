import numpy as np
import pytest
from test_eval import make_data

torch = pytest.importorskip("torch")

from nextplay.eval.protocol import eval_set, popularity_order  # noqa: E402
from nextplay.models import rqvae, tiger  # noqa: E402

RQ = rqvae.Config(codes=8, latent=8, hidden=16, epochs=3, batch=64)
SMALL = tiger.Config(dim=16, heads=2, layers=1, feedforward=32, codes=8, history=5, batch=32, max_epochs=1, beam=20)


def text(n: int) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n, 12)).astype(np.float32)


def make_ids(n: int) -> np.ndarray:
    model, log = rqvae.train(RQ, text(n))
    assert log[-1]["loss"] < log[0]["loss"]
    return rqvae.unique_ids(rqvae.assign(model, text(n)), RQ.codes)


def test_unique_ids_distinguish_items_with_the_same_codes() -> None:
    codes = np.array([[1, 2, 3], [1, 2, 3], [4, 5, 6], [1, 2, 3]])
    ids = rqvae.unique_ids(codes, size=8)
    assert ids[:, 3].tolist() == [0, 1, 0, 2] and rqvae.collisions(ids) == 0
    assert rqvae.collisions(rqvae.unique_ids(np.zeros((5, 3), np.int64), size=2)) == 3  # a group beyond the size


def test_trie_masks_only_real_continuations_for_any_subset() -> None:
    ids = np.array([[0, 1, 2, 0], [0, 1, 2, 3], [0, 4, 5, 0], [6, 7, 7, 1]])
    trie = tiger.Trie(ids, np.array([0, 1, 2, 3]), size=8)
    assert trie.mask(torch.zeros(1, 0, dtype=torch.long), 0)[0].nonzero().flatten().tolist() == [0, 6]
    assert trie.mask(torch.tensor([[0]]), 1)[0].nonzero().flatten().tolist() == [1, 4]
    assert trie.mask(torch.tensor([[0, 1, 2]]), 3)[0].nonzero().flatten().tolist() == [0, 3]  # not contiguous: 0 and 3
    assert trie.item(ids).tolist() == [0, 1, 2, 3]
    subset = tiger.Trie(ids, np.array([1, 3]), size=8)  # only the items with last codes 3 and 1
    assert subset.mask(torch.tensor([[0, 1, 2]]), 3)[0].nonzero().flatten().tolist() == [3]
    assert subset.item(ids[[1, 3]]).tolist() == [1, 3]


def test_beam_search_returns_only_real_distinct_items_in_score_order() -> None:
    data = make_data()
    ids = make_ids(data.n_items)
    model = tiger.Tiger(SMALL, ids)
    available = np.flatnonzero(data.available_at < data.bounds[1][1])
    trie = tiger.Trie(ids, available, SMALL.codes)
    es = eval_set(data, 1).subset(10)
    history = tiger.history_matrix(data, es.rows, SMALL.history)
    codes, score = model.beam_search(history, trie, SMALL.beam)
    for c, s in zip(codes.numpy(), score.numpy(), strict=True):
        finite = np.isfinite(s)
        assert (np.diff(s[finite]) <= 1e-6).all()
        items = trie.item(c[finite])
        assert len(set(items.tolist())) == len(items) and set(items.tolist()) <= set(available.tolist())
    # asking for more beams than the trie has items leaves -inf rows instead of failing
    few = tiger.Trie(ids, available[:3], SMALL.codes)
    _, score = model.beam_search(history, few, 10)
    assert np.isfinite(score.numpy()).sum(axis=1).tolist() == [3] * 10


def test_mix_spreads_cold_items_and_never_repeats() -> None:
    main, cold = np.arange(100, 130), np.arange(0, 6)
    out = tiger.mix(main, cold, 0.2, k=20)
    assert len(out) == 20 and len(set(out.tolist())) == 20
    assert sorted(set(out.tolist()) & set(cold.tolist())) == [0, 1, 2, 3]
    assert tiger.mix(main, cold, 0.0, k=10).tolist() == main[:10].tolist()
    assert tiger.mix(main, np.array([100, 101]), 0.5, k=6).tolist() == [100, 101, 102, 103, 104, 105]  # overlap


def test_training_runs_and_recommender_feeds_the_protocol() -> None:
    from nextplay.eval.protocol import evaluate

    data = make_data()
    ids = make_ids(data.n_items)
    full = eval_set(data, 1)
    available = np.flatnonzero(data.available_at < data.bounds[1][1])
    trie = tiger.Trie(ids, available, SMALL.codes)
    backfill = popularity_order(data, full.cutoff)
    model, log = tiger.train(SMALL, data, ids, full.cutoff, trie, full.subset(40), backfill)
    assert log and np.isfinite(log[0]["loss"])
    cold_items = np.setdiff1d(available, np.unique(data.item[data.ts < full.cutoff]))
    cold = tiger.Trie(ids, cold_items, SMALL.codes) if len(cold_items) else None
    scores = evaluate(tiger.recommender(model, trie, cold, 0.1), full.subset(60), backfill)
    assert len(scores.rank) == 60


def test_epsilon_rule_and_full_run(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from nextplay.generative import pick_epsilon, run

    assert pick_epsilon({0.0: (0.10, 0.00), 0.1: (0.098, 0.01), 0.3: (0.08, 0.05)}) == 0.1  # 0.3 falls below 95%
    data = make_data()
    out = Path(str(tmp_path))
    run(
        data,
        text(data.n_items),
        out,
        RQ,
        [SMALL],
        {},
        monitor_events=40,
        resamples=100,
        meta={},
        epsilons=(0.0, 0.1),
        seeds=(0, 1),
    )
    summary = json.loads((out / "summary_tiger.json").read_text())
    assert summary["slices"]["all"]["events"] == len(eval_set(data, 1).rows) and summary["epsilon"] in (0.0, 0.1)
    assert (out / "ranks_tiger_no_eps_s1.parquet").exists() and (out / "semantic_ids.json").exists()
    assert "tiger - tiger_no_eps" in json.loads((out / "differences_tiger.json").read_text())
