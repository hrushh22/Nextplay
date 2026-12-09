"""Refit mode (test and holdout windows): frozen settings, the epoch rule, the holdout lock, all-catalogue ranks, the
LLM candidate export and the parallel path, all on tiny synthetic data."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from test_eval import make_data

torch = pytest.importorskip("torch")

from test_tiger import RQ  # noqa: E402
from test_tiger import SMALL as TIGER_SMALL  # noqa: E402

from nextplay import baselines, generative, ranking, retrieval, sequential  # noqa: E402
from nextplay.eval.protocol import all_catalogue, eval_set, evaluate, popularity_order  # noqa: E402
from nextplay.frozen import (  # noqa: E402
    Frozen,
    epoch_record,
    epochs_for,
    is_allcat,
    peak_epochs,
    verify_lock,
    write_lock,
)
from nextplay.models import dcn, sasrec, twotower  # noqa: E402

TWOTOWER = twotower.Config(dim=16, hidden=32, batch=64, uniform_negatives=32, max_epochs=1, train_days=None)
SASREC = sasrec.Config(dim=16, layers=1, length=8, batch=32, max_epochs=3, patience=10)


def curve(metric: str, *values: float) -> list[dict[str, float]]:
    return [{"epoch": i, metric: v} for i, v in enumerate(values)]


def tree(tmp_path: Path, files: dict[str, Any], window: str = "test") -> Frozen:
    """A repository copy with committed-looking validation results, and a Frozen reading them."""
    folder = tmp_path / "results" / "video_games"
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(json.dumps(content), encoding="utf-8")
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "code.py").write_text("x = 1\n", encoding="utf-8")
    return Frozen(folder, window, tmp_path)


def test_epoch_rule_uses_the_seeds_curve_when_recorded_else_the_tuning_curve() -> None:
    config = {"name": "m", "dim": 8, "seed": 0}
    tuning = [
        {"config": {**config, "dim": 4}, "epochs": curve("m", 9, 1)},  # another setting
        {"config": config, "epochs": curve("m", 0.1, 0.3, 0.3, 0.2)},
    ]
    summary = {"config": config, "tuning": tuning}
    assert peak_epochs(curve("m", 0.1, 0.3, 0.3), "m") == 2  # first maximum, 0-indexed epoch + 1
    assert epochs_for(summary, 0, "m") == (2, "seed_validation_peak")  # the tuning run is seed 0's own run
    assert epochs_for(summary, 2, "m") == (2, "chosen_setting_tuning_curve")
    recorded = summary | {"seed_logs": {"2": curve("m", 0.1, 0.2, 0.3, 0.4)}}
    assert epochs_for(recorded, 2, "m") == (4, "seed_validation_peak")
    record = epoch_record(recorded, (0, 2), "m")
    assert record["epochs"] == {"0": 2, "2": 4} and record["rules"]["0"] == "seed_validation_peak"
    with pytest.raises(ValueError):
        epochs_for({"config": {"dim": 1}, "tuning": tuning}, 0, "m")


def test_lock_is_written_and_verified(tmp_path: Path) -> None:
    frozen = tree(tmp_path, {"val/summary_x.json": {"config": {"days": 3}}})
    path = tmp_path / "results" / "video_games" / "val" / "summary_x.json"
    with pytest.raises(RuntimeError, match="missing"):
        Frozen(frozen.folder, "holdout", tmp_path)
    write_lock(tmp_path, "abc123", [path])
    lock = verify_lock(tmp_path)
    assert lock["code_commit"] == "abc123" and list(lock["files"]) == ["results/video_games/val/summary_x.json"]
    held = Frozen(frozen.folder, "holdout", tmp_path)
    assert held.read("val/summary_x.json") == {"config": {"days": 3}}
    assert held.record()["lock_commit"] == "abc123"
    (frozen.folder / "val" / "summary_y.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not in"):
        held.read("val/summary_y.json")
    path.write_text('{"config": {"days": 7}}', encoding="utf-8")  # a settings file changed after the lock
    with pytest.raises(RuntimeError, match="does not match"):
        Frozen(frozen.folder, "holdout", tmp_path)
    path.write_text(json.dumps({"config": {"days": 3}}), encoding="utf-8")
    verify_lock(tmp_path)
    (tmp_path / "src" / "code.py").write_text("x = 2\n", encoding="utf-8")  # the code changed after the lock
    with pytest.raises(RuntimeError, match="code"):
        verify_lock(tmp_path)


def test_all_catalogue_allows_items_not_yet_available() -> None:
    data = make_data()
    es = eval_set(data, 1)
    i = int(np.argmin(data.ts[es.rows]))
    row = es.rows[i]
    later = np.flatnonzero(data.available_at > data.ts[row])
    later = later[~np.isin(later, es.history(i)) & (later != data.item[row])]
    assert len(later)
    one = es.subset(len(es.rows))
    one.rows = es.rows[i : i + 1]
    backfill = popularity_order(data, es.cutoff)

    def recommend(_: object, index: np.ndarray) -> list[np.ndarray]:
        return [np.array([later[0], data.item[row]], dtype=np.int64) for _ in index]

    assert evaluate(recommend, one, backfill).rank.tolist() == [0]  # the unavailable item is dropped
    every = all_catalogue(one)
    assert every.rows is one.rows and (every.data.available_at == 0).all()
    assert evaluate(recommend, every, backfill).rank.tolist() == [1]  # it is allowed under S1


def test_baselines_refit_uses_the_validation_setting_and_writes_s1_ranks(tmp_path: Path) -> None:
    data = make_data()
    results = tmp_path / "results" / "video_games"
    baselines.run(data, results / "val", 1, ["popularity"], 100, 50, {})
    frozen = tree(tmp_path, {})
    out = tmp_path / "test"
    baselines.run(data, out, 2, ["popularity"], 100, 50, {"code_commit": "t"}, frozen)
    chosen = json.loads((results / "val" / "summary_popularity.json").read_text())["config"]
    summary = json.loads((out / "summary_popularity.json").read_text())
    assert summary["config"] == chosen and summary["window"] == 2 and summary["tuning"] == []
    assert summary["refit"]["settings"] == ["results/video_games/val/summary_popularity.json"]
    ranks = pl.read_parquet(out / "ranks_popularity.parquet")
    every = pl.read_parquet(out / "ranks_popularity_allcat.parquet")
    es = eval_set(data, 2)
    assert ranks.height == every.height == len(es.rows)  # same events in the same order
    assert ranks["user"].to_numpy().tolist() == es.users.tolist() == every["user"].to_numpy().tolist()
    assert is_allcat(out / "ranks_popularity_allcat.parquet") and not is_allcat(out / "ranks_twotower_s1.parquet")


def test_holdout_needs_the_lock_and_skips_s1(tmp_path: Path) -> None:
    data = make_data()
    results = tmp_path / "results" / "video_games"
    baselines.run(data, results / "val", 1, ["popularity"], 100, 50, {})
    tree(tmp_path, {})
    with pytest.raises(RuntimeError, match="missing"):
        Frozen(results, "holdout", tmp_path)
    write_lock(tmp_path, "abc", [results / "val" / "summary_popularity.json"])
    out = tmp_path / "holdout"
    baselines.run(data, out, 3, ["popularity"], 100, 50, {}, Frozen(results, "holdout", tmp_path))
    assert (out / "ranks_popularity.parquet").exists() and not (out / "ranks_popularity_allcat.parquet").exists()
    assert json.loads((out / "summary_popularity.json").read_text())["refit"]["lock_commit"] == "abc"


def test_twotower_refit_trains_the_fixed_epochs(tmp_path: Path) -> None:
    data = make_data()
    text = np.random.default_rng(0).normal(size=(data.n_items, 12)).astype(np.float32)
    summary = {
        "config": TWOTOWER.to_json(),
        "tuning": [{"config": TWOTOWER.to_json(), "epochs": curve("recall@100", 0.1, 0.3)}],
    }
    frozen = tree(tmp_path, {"twotower/summary_twotower.json": summary})
    retrieval.refit(data, text, tmp_path / "out", 2, frozen, {}, 50, {}, seeds=(0, 1))
    out = tmp_path / "out"
    result = json.loads((out / "summary_twotower.json").read_text())
    assert result["window"] == 2 and result["refit"]["epoch_rule"]["epochs"] == {"0": 2, "1": 2}
    assert result["refit"]["epoch_rule"]["rules"]["1"] == "chosen_setting_tuning_curve"
    for name in ("twotower", "no_text", "no_logq", "no_id_dropout"):
        assert (out / f"ranks_{name}_s1.parquet").exists() and (out / f"ranks_{name}_s0_allcat.parquet").exists()
    assert pl.read_parquet(out / "ranks_twotower_s0.parquet").height == len(eval_set(data, 2).rows)


def test_sasrec_refit_and_the_parallel_path_matches_the_sequential_one(tmp_path: Path) -> None:
    data = make_data()
    summary = {
        "config": SASREC.to_json(),
        "tuning": [{"config": SASREC.to_json(), "epochs": curve("ndcg@10", 0.1, 0.3, 0.2)}],
    }
    frozen = tree(tmp_path, {"sasrec/summary_sasrec.json": summary})
    meta = {"code_commit": "t"}
    sequential.refit(data, tmp_path / "one", 2, frozen, {}, 50, meta, ["cpu"], seeds=(0, 1))
    sequential.refit(data, tmp_path / "two", 2, frozen, {}, 50, meta, ["cpu", "cpu"], seeds=(0, 1))
    result = json.loads((tmp_path / "one" / "summary_sasrec.json").read_text())
    assert result["refit"]["epoch_rule"]["epochs"] == {"0": 2, "1": 2} and result["tuning"] == []
    for seed in (0, 1):
        for suffix in ("", "_allcat"):
            name = f"ranks_sasrec_s{seed}{suffix}.parquet"
            assert pl.read_parquet(tmp_path / "one" / name).equals(pl.read_parquet(tmp_path / "two" / name))
    assert not pl.read_parquet(tmp_path / "one" / "ranks_sasrec_s0.parquet").equals(
        pl.read_parquet(tmp_path / "one" / "ranks_sasrec_s1.parquet")
    )  # the seeds differ


def test_fixed_training_has_no_monitor_and_logs_its_epochs() -> None:
    data = make_data()
    cutoff = eval_set(data, 2).cutoff
    _, recommend = sequential.train_fixed(SASREC, data, cutoff, 2)
    es = eval_set(data, 2).subset(5)
    assert len(recommend(es, np.arange(5))) == 5
    ids = np.random.default_rng(0).permutation(data.n_items * 4)[: data.n_items * 4].reshape(-1, 4)[: data.n_items]
    ids = ids % TIGER_SMALL.codes
    model, log = generative.train_fixed(TIGER_SMALL, data, ids.astype(np.int64), cutoff, 2)
    assert [e["epoch"] for e in log] == [0, 1] and model is not None


def test_tiger_refit_uses_the_frozen_epsilon_and_writes_s1_ranks(tmp_path: Path) -> None:
    data = make_data()
    text = np.random.default_rng(0).normal(size=(data.n_items, 12)).astype(np.float32)
    summary = {
        "config": TIGER_SMALL.to_json(),
        "tuning": [{"config": TIGER_SMALL.to_json(), "epochs": curve("recall@100", 0.1, 0.2)}],
    }
    frozen = tree(tmp_path, {"tiger/summary_tiger.json": summary, "tiger/tuning_epsilon.json": {"chosen": 0.1}})
    out = tmp_path / "out"
    generative.refit(data, text, out, RQ, 2, frozen, {}, 50, {}, ["cpu"], seeds=(0, 1))
    result = json.loads((out / "summary_tiger.json").read_text())
    assert result["epsilon"] == 0.1 and result["window"] == 2
    assert result["refit"]["epoch_rule"]["epochs"] == {"0": 2, "1": 2} and result["tuning"] == []
    assert json.loads((out / "summary_tiger_no_eps.json").read_text())["epsilon"] == 0.0
    for name in ("tiger", "tiger_no_eps"):
        for seed in (0, 1):
            assert pl.read_parquet(out / f"ranks_{name}_s{seed}_allcat.parquet").height == len(eval_set(data, 2).rows)
    assert (out / "semantic_ids.json").exists() and "tiger - tiger_no_eps" in json.loads(
        (out / "differences_tiger.json").read_text()
    )


def test_ranker_refit_exports_llm_candidates_and_s1_ranks(tmp_path: Path) -> None:
    data = make_data()
    items = pl.DataFrame(
        {
            "item": range(data.n_items),
            "store": [f"s{i % 3}" for i in range(data.n_items)],
            "categories": ["a"] * data.n_items,
        }
    )
    text = np.random.default_rng(0).normal(size=(data.n_items, 12)).astype(np.float32)
    summary = {
        "config": TWOTOWER.to_json(),
        "tuning": [{"config": TWOTOWER.to_json(), "epochs": curve("recall@100", 0.1, 0.3)}],
    }
    frozen = tree(tmp_path, {"twotower/summary_twotower.json": summary})
    refit = ranking.Refit(
        frozen, dcn.Config(max_epochs=2, hidden=(8,)), epoch_record(summary, (0, 1), "recall@100"), True, True
    )
    out = tmp_path / "out"
    ranking.run(
        data, items, text, out, TWOTOWER, 1, dcn.Config(), {}, window=2, seeds=(0, 1), train_events=None,
        ranker_days=120, n_candidates=20, resamples=50, refit=refit,
    )  # fmt: skip
    es = eval_set(data, 2)
    for name in ("two_stage", "retrieval_only"):
        every = pl.read_parquet(out / f"ranks_{name}_s1_allcat.parquet")
        assert every.height == len(es.rows) and every["user"].to_numpy().tolist() == es.users.tolist()
    assert not (out / "tuning_ranker.json").exists() and (out / "ranks_no_user_s0.parquet").exists()
    summary_out = json.loads((out / "summary_two_stage.json").read_text())
    assert summary_out["window"] == 2 and summary_out["refit"]["epoch_rule"]["epochs"] == {"0": 2, "1": 2}
    sample = pl.read_parquet(out / "llm_candidates.parquet")
    users = np.unique(es.users)
    assert sample.height == min(2000, len(users)) and set(sample["user"]) <= set(users.tolist())
    assert sample.columns == ["user", "row", "target", "candidates", "dcn_scores", "history", "prior", "cold"]
    for r in sample.iter_rows(named=True):
        i = r["row"]
        assert (
            es.users[i] == r["user"] and es.rows[i] == es.rows[np.flatnonzero(es.users == r["user"])[0]]
        )  # first event
        assert es.targets[i] == r["target"] and len(r["candidates"]) == len(r["dcn_scores"]) == 20
        assert r["history"] == es.history(i)[-20:].tolist() and r["prior"] == es.prior[i]
    # the holdout run needs no ablations, S1 or export
    held = tmp_path / "held"
    again = ranking.Refit(frozen, refit.ranker, refit.rule, ablations=False)
    ranking.run(
        data, items, text, held, TWOTOWER, 1, dcn.Config(), {}, window=3, seeds=(0,), train_events=None,
        ranker_days=120, n_candidates=20, resamples=50, refit=again,
    )  # fmt: skip
    assert (held / "ranks_two_stage_s0.parquet").exists() and not (held / "ranks_no_user_s0.parquet").exists()
    assert not list(held.glob("*allcat*")) and not (held / "llm_candidates.parquet").exists()
