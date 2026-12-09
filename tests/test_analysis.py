"""The M7 analysis on a synthetic dataset: rank discovery, verdicts with Holm, peeking, the A/B replay, end to end."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from nextplay import abtest, analysis
from nextplay.eval.protocol import Data, Scores, build_data, eval_set
from nextplay.eval.report import ranks_table

DAY = analysis.DAY_MS
T1, T2, T3, END = 400 * DAY, 580 * DAY, 760 * DAY, 940 * DAY


def synthetic(users: int = 400, items: int = 60, seed: int = 0) -> tuple[Data, pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(users):
        times = np.sort(
            np.concatenate(
                [rng.integers(0, T1, 2), rng.integers(T1, T2, 1), rng.integers(T2, T3, 2), rng.integers(T3, END, 1)]
            )
        )
        for k, ts in enumerate(times):
            fresh = ts >= T2 and rng.random() < 0.3  # items first seen in test or holdout: cold-item events
            item = int(rng.integers(items, items + 10)) if fresh else int(rng.integers(0, items))
            rows.append((u, item, int(ts), k))
    events = pl.DataFrame(rows, schema=["user", "item", "ts", "prior"], orient="row")
    events = events.with_columns(
        window=pl.when(pl.col("ts") < T1)
        .then(0)
        .when(pl.col("ts") < T2)
        .then(1)
        .when(pl.col("ts") < T3)
        .then(2)
        .otherwise(3),
        first_ts=pl.col("ts").min().over("item"),
        in_core=pl.lit(False),
    )
    first = events.group_by("item").agg(pl.col("ts").min().alias("available_at"))
    table = (
        pl.DataFrame({"item": np.arange(items + 10)})
        .join(first, on="item", how="left")
        .with_columns(
            date_source=pl.when(pl.col("item") % 3 == 0).then(pl.lit("first_event")).otherwise(pl.lit("listed"))
        )
    )
    bounds = {1: (T1, T2), 2: (T2, T3), 3: (T3, END)}
    users_table = pl.DataFrame({"user": np.arange(users), "user_id": [f"U{u:05d}" for u in range(users)]})
    return build_data(events, table, bounds), table, users_table


def write_ranks(folder: Path, data: Data, window: int, name: str, quality: float, seeds: int, seed: int) -> None:
    """A system whose target lands in the top 10 with probability `quality`."""
    es = eval_set(data, window)
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for s in range(seeds):
        good = rng.random(len(es.rows)) < quality
        rank = np.where(good, rng.integers(0, 10, len(es.rows)), rng.integers(10, 300, len(es.rows)))
        table = ranks_table(es, Scores(rank=rank.astype(np.int64), coverage_at_10=0.0))
        suffix = f"_s{s}" if seeds > 1 else ""
        table.write_parquet(folder / f"ranks_{name}{suffix}.parquet")


def test_rank_files_are_grouped_by_system_seed_and_variant(tmp_path: Path) -> None:
    data, _, _ = synthetic(users=50)
    folder = tmp_path / "nextplay-ranker-test-video-games"
    write_ranks(folder, data, 2, "two_stage", 0.3, 3, 0)
    write_ranks(folder, data, 2, "popularity", 0.1, 1, 1)
    write_ranks(folder, data, 2, "popularity_allcat", 0.1, 1, 2)
    write_ranks(tmp_path / "nextplay-sasrec-holdout-video-games", data, 3, "sasrec", 0.2, 3, 3)
    found = analysis.find_ranks(tmp_path, "test")
    assert sorted(found) == ["popularity", "popularity_allcat", "two_stage"]
    assert len(found["two_stage"]) == 3
    assert list(analysis.find_ranks(tmp_path, "holdout")) == ["sasrec"]


def test_verdicts_apply_holm_and_the_question_rules(tmp_path: Path) -> None:
    data, _, _ = synthetic()
    for name, quality in (("two_stage", 0.6), ("sasrec", 0.1), ("tiger", 0.3), ("twotower", 0.3)):
        write_ranks(tmp_path / f"nextplay-{name}-test-x", data, 2, name, quality, 3, hash(name) % 100)
    result = analysis.verdicts(analysis.find_ranks(tmp_path, "test"), resamples=300)
    assert result["complete"]
    assert np.isfinite(result["Q2"]["diff"])
    assert result["Q1"]["verdict"] == "beats" and result["Q1"]["holm_rejected"]
    assert result["Q2"]["verdict"] in ("inconclusive", "beats", "loses")
    assert result["Q2"]["verdict"] != "matches"
    assert analysis.verdicts({"two_stage": [], "sasrec": []}, 10) == {"complete": False, "missing": ["Q2"]}


def test_daily_peeking_inflates_false_positives_and_bonferroni_controls_them() -> None:
    rng = np.random.default_rng(0)
    values = rng.random(3000)
    days = np.sort(rng.integers(0, 60, 3000))
    result = analysis.peeking(values, days, simulations=200)
    assert result["naive"] > 0.08
    assert result["bonferroni"] <= 0.05


def test_replay_assigns_by_hash_and_finds_a_real_effect(tmp_path: Path) -> None:
    data, _, users = synthetic(users=2000)
    write_ranks(tmp_path / "nextplay-sasrec-holdout-x", data, 3, "sasrec", 0.2, 3, 0)
    write_ranks(tmp_path / "nextplay-ranker-holdout-x", data, 3, "two_stage", 0.5, 3, 1)
    write_ranks(tmp_path / "nextplay-sasrec-test-x", data, 2, "sasrec", 0.2, 3, 2)
    es = eval_set(data, 3)
    events = analysis.event_table(data, es.rows, es.cutoff, pl.DataFrame({"item": [0]}))
    user_ids = users.sort("user")["user_id"].to_numpy()
    result = analysis.replay(
        analysis.find_ranks(tmp_path, "holdout"), analysis.find_ranks(tmp_path, "test")["sasrec"], user_ids, events, 300
    )
    main = result["all"]
    assert main["valid"]
    assert main["effects"]["welch"]["lo"] > 0
    ids = np.unique(es.users)
    assert main["users"]["treatment"] == int(abtest.treated(list(user_ids[ids])).sum())


def test_test_and_holdout_runs_write_their_reports(tmp_path: Path) -> None:
    data, items, users = synthetic(users=600)
    inputs = tmp_path / "input"
    for name, quality in (("two_stage", 0.5), ("sasrec", 0.3), ("tiger", 0.3), ("twotower", 0.3), ("popularity", 0.1)):
        seeds = 1 if name == "popularity" else 3
        write_ranks(inputs / f"nextplay-{name}-test-x", data, 2, name, quality, seeds, len(name))
        write_ranks(inputs / f"nextplay-{name}-test-x", data, 2, f"{name}_allcat", quality * 0.9, seeds, len(name) + 1)
    write_ranks(inputs / "nextplay-sasrec-holdout-x", data, 3, "sasrec", 0.3, 3, 7)
    write_ranks(inputs / "nextplay-ranker-holdout-x", data, 3, "two_stage", 0.5, 3, 8)
    out = tmp_path / "out"
    out.mkdir()
    analysis.run_test(data, items, inputs, out, 200, {"code_commit": "test"})
    verdicts = json.loads((out / "verdicts.json").read_text())
    assert verdicts["verdicts"]["complete"] and verdicts["sensitivity"]["S1 all-catalogue"]["complete"]
    report = json.loads((out / "analysis_test.json").read_text())
    assert {"drift", "staleness", "failures", "ab_plan"} <= set(report)
    assert 0 <= report["ab_plan"]["aa_false_positive_rate"] <= 0.15
    analysis.run_holdout(data, items, users, inputs, out, 200, {"code_commit": "test"})
    replay = json.loads((out / "ab_replay.json").read_text())
    assert replay["ab_replay"]["all"]["valid"]
    assert "S2: 2023-03 and 2023-04 only" in replay["ab_replay"]
