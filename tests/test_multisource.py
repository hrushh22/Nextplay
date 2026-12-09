import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_eval import make_data

torch = pytest.importorskip("torch")

from nextplay import features, multisource  # noqa: E402
from nextplay.eval.protocol import Data, EvalSet, eval_set, popularity_order  # noqa: E402
from nextplay.models import dcn, sasrec, twotower  # noqa: E402
from nextplay.multisource import (  # noqa: E402
    MISSING,
    SOURCES,
    Settings,
    assemble,
    chosen_sasrec,
    find_ranks,
    fit_sources,
    positions,
    read_candidates,
    run,
    sasrec_ranked,
    sasrec_seed,
    source_features,
    train_sasrec_fixed,
)
from nextplay.ranking import CANDIDATES  # noqa: E402

TOWER = twotower.Config(dim=16, hidden=32, batch=64, uniform_negatives=32, max_epochs=1, train_days=None)
SEQ = sasrec.Config(dim=8, layers=1, heads=1, length=10, batch=64, max_positions=512, max_epochs=1)
SETTINGS = Settings(
    TOWER,
    1,
    SEQ,
    1,
    {"alpha": 0.85, "neighbours": 20, "history_length": 3, "decay": 0.5, "train_days": None},
    30,
)


def ints(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def text_for(n: int) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n, 12)).astype(np.float32)


def items_for(n: int) -> pl.DataFrame:
    return pl.DataFrame({"item": range(n), "store": [f"s{i % 3}" for i in range(n)], "categories": ["a"] * n})


def test_quotas_dedup_and_fill() -> None:
    lists = [ints(1, 2, 3, 4), ints(2, 5, 6), ints(7), ints(1, 8)]
    # an item counts for the first source that proposes it: SASRec's 2 is skipped, popularity's 1 as well
    assert assemble(lists, (2, 2, 1, 1), 6).tolist() == [1, 2, 5, 6, 7, 8]
    # unused slots are filled from the sources in order, without repeats
    lists = [ints(1, 2, 3), ints(1, 4, 5), ints(), ints(9)]
    assert assemble(lists, (1, 1, 1, 1), 5).tolist() == [1, 4, 9, 2, 3]
    assert len(set(assemble(lists, (1, 1, 1, 1), 6).tolist())) == 6
    with pytest.raises(ValueError):
        assemble(lists, (1, 1, 1, 1), 7)
    assert sum(multisource.QUOTAS) == CANDIDATES


def test_source_features_mark_membership_and_rank() -> None:
    assert positions(ints(5, 3, 9), ints(9, 4, 5)).tolist() == [2, -1, 0]
    assert positions(ints(), ints(1)).tolist() == [-1]
    lists = [[ints(5, 3)], [ints(3)], [ints()], [ints(7, 5)]]
    x = source_features(lists, np.array([[3, 5, 8]], dtype=np.int32))
    assert x.shape == (1, 3, 8)
    assert x[0, :, :4].tolist() == [[1, 1, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]]
    assert x[0, 0, 4] == pytest.approx(np.log1p(1)) and x[0, 0, 6] == MISSING
    assert x[0, 1, 7] == pytest.approx(np.log1p(1)) and x[0, 2, 4] == MISSING
    assert len(multisource.NAMES) == len(features.NAMES) + 8


def sequential_for(data: Data, es: EvalSet, cutoff: int, depth: int = 30) -> list[Any]:
    items, _ = sasrec_ranked(train_sasrec_fixed(SEQ, data, cutoff, 1, "cpu"), cutoff, es, depth, "cpu")
    return list(items)


def test_no_source_sees_events_at_or_after_its_cutoff() -> None:
    data = make_data()
    es = eval_set(data, 1).subset(25)
    for cutoff in (es.cutoff, es.cutoff - 60 * features.DAY_MS):  # the scored window's and the ranker's older one
        own = EvalSet(data, 1, es.rows)
        before = fit_sources(data, text_for(data.n_items), cutoff, SETTINGS, 0, popularity_order(data, cutoff))
        # events at or after the cutoff, of users outside the sample, are moved to another item
        changed = make_data()
        later = (changed.ts >= cutoff) & ~np.isin(changed.user, es.users)
        assert later.any()
        changed.item[later] = 0
        after = fit_sources(changed, text_for(data.n_items), cutoff, SETTINGS, 0, popularity_order(changed, cutoff))
        same = EvalSet(changed, 1, es.rows)
        a = before.lists(own, 30, sequential_for(data, own, cutoff))
        b = after.lists(same, 30, sequential_for(changed, same, cutoff))
        for x, y in zip(a, b, strict=True):
            assert all(np.array_equal(u, v) for u, v in zip(x, y, strict=True))


def test_candidates_are_unique_available_and_unseen() -> None:
    data = make_data()
    es = eval_set(data, 1).subset(30)
    sources = fit_sources(data, text_for(data.n_items), es.cutoff, SETTINGS, 0, popularity_order(data, es.cutoff))
    table = features.item_table(data, items_for(data.n_items), text_for(data.n_items), es.cutoff)
    part, hits = multisource.featurise(sources, table, es, sequential_for(data, es, es.cutoff), (10, 5, 3, 2), 20, 25)
    assert part.x.shape == (30, 20, len(multisource.NAMES)) and hits.shape == (30, len(SOURCES))
    assert np.isfinite(part.x).all()
    for i, row in enumerate(es.rows):
        c = part.candidates[i]
        assert len(set(c.tolist())) == 20
        assert not np.isin(c, es.history(i)).any() and (data.available_at[c] <= data.ts[row]).all()
    score = part.x[..., features.NAMES.index("score")]
    assert (np.diff(score, axis=1) <= 1e-6).all()  # sorted by two-tower score
    indicators = part.x[..., len(features.NAMES) : len(features.NAMES) + len(SOURCES)]
    assert (indicators.sum(axis=2) >= 1).all()  # every candidate comes from some source


def test_chosen_sasrec_reads_the_best_epoch() -> None:
    config = SEQ.to_json()
    epochs = [{"epoch": 0, "ndcg@10": 0.1}, {"epoch": 1, "ndcg@10": 0.3}, {"epoch": 2, "ndcg@10": 0.2}]
    cfg, n = chosen_sasrec({"config": config, "tuning": [{"config": config | {"seed": 0}, "epochs": epochs}]})
    assert cfg == SEQ and n == 2


def test_find_ranks_groups_seeds(tmp_path: Path) -> None:
    frame = pl.DataFrame({"user": [1], "prior": [1], "cold": [False], "rank": [0]})
    for name in ("ranks_two_stage_s0", "ranks_two_stage_s1", "ranks_popularity", "ranks_no_user_s0"):
        frame.write_parquet(tmp_path / f"{name}.parquet")
    found = find_ranks(tmp_path)
    assert {k: len(v) for k, v in found.items()} == {"two_stage": 2, "popularity": 1}


def test_both_steps_write_every_result(tmp_path: Path) -> None:
    data = make_data()
    full = eval_set(data, 1)
    options: dict[str, Any] = {"train_events": None, "ranker_days": 120, "depth": 25}
    # step 1 (GPU in production): stands in for sequential.py by saving validation weights, then writes candidates
    for s in (0, 1):
        saved = train_sasrec_fixed(replace(SEQ, seed=s), data, full.cutoff, 1, "cpu")
        torch.save({"config": replace(SEQ, seed=s).to_json(), "state": saved.state_dict()}, tmp_path / f"w{s}.pt")
        sasrec_seed(data, tmp_path / "sasrec", s, SEQ, 1, tmp_path / f"w{s}.pt", **options)
    scored = read_candidates(tmp_path / "sasrec" / "sasrec_scored_s0.parquet", len(full.rows))
    assert len(scored) == len(full.rows) and all(0 < len(x) <= 25 for x in scored)
    expected_scored = sasrec_ranked(saved, full.cutoff, full, 25, "cpu")[0]  # seed 1's, as `saved` is the last one
    again = read_candidates(tmp_path / "sasrec" / "sasrec_scored_s1.parquet", len(full.rows))
    assert all(np.array_equal(x, y) for x, y in zip(again, expected_scored, strict=True))
    # step 2 (CPU) reads them
    run(
        data,
        items_for(data.n_items),
        text_for(data.n_items),
        tmp_path / "rank",
        SETTINGS,
        dcn.Config(max_epochs=2, hidden=(8,)),
        tmp_path / "sasrec",
        {},
        seeds=(0, 1),
        monitor_events=100,
        budget=20,
        quotas=(10, 5, 3, 2),
        resamples=100,
        **options,
    )
    out = tmp_path / "rank"
    summary = json.loads((out / "summary_multisource.json").read_text())
    assert summary["slices"]["all"]["events"] == len(full.rows) and summary["seeds"] == [0, 1]
    recall = summary["candidate_recall"]
    assert set(recall) == {*SOURCES, "union"} and all(0 <= v <= 1 for v in recall.values())
    assert recall["union"] <= sum(recall[s] for s in SOURCES) + 1e-9
    seed = json.loads((out / "multisource.json").read_text())["seeds"][0]
    assert 0 <= seed["group_auc"] <= 1 and seed["after"]["reliability"]
    # a second run over the same events can be compared with the first
    own = [pl.read_parquet(out / f"ranks_multisource_s{s}.parquet") for s in (0, 1)]
    multisource.finish(out, (0, 1), {"again": own}, resamples=100)
    assert "multisource - again" in json.loads((out / "differences_multisource.json").read_text())
    # candidates made for other events are refused
    (tmp_path / "sasrec" / "sasrec_s0.json").write_text('{"learn_events": 1, "scored_events": 1}')
    with pytest.raises(AssertionError):
        multisource.run_seed(
            data, items_for(data.n_items), text_for(data.n_items), out, 0, SETTINGS, dcn.Config(), tmp_path / "sasrec"
        )
