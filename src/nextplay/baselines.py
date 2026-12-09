"""Tune and score the non-neural baselines on one window (validation by default).

    python -m nextplay.baselines --data <folder with events/items parquet> --split split.json --out results

Settings are chosen by NDCG@10 on a fixed sample of the window's events, then the chosen setting is scored on every
event. Only validation is used for choosing. With --window test or holdout nothing is tuned: each system is refit on
the events before the window with the setting in its committed validation summary (--frozen), and the test window
also scores the all-catalogue sensitivity check (S1) into ranks_<system>_allcat.parquet.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from nextplay.eval.metrics import per_event, per_user
from nextplay.eval.protocol import (
    Data,
    EvalSet,
    Recommender,
    all_catalogue,
    eval_set,
    evaluate,
    load_data,
    popularity_order,
)
from nextplay.eval.report import compare, ranks_table, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.frozen import WINDOWS, Frozen, commit_from_env
from nextplay.models import bpr, covis, popularity

SLICES = {"light_max": 2, "heavy_min": 8}  # from the data card, fixed in the pre-registration


def score_ndcg(model: Recommender, es: EvalSet, backfill: np.ndarray) -> float:
    ranks = evaluate(model, es, backfill).rank
    return float(per_user(es.users, per_event(ranks))[1][:, 0].mean())


def grid(**choices: list[Any]) -> list[dict[str, Any]]:
    return [dict(zip(choices, values, strict=True)) for values in itertools.product(*choices.values())]


def candidates(data: Data, cutoff: int) -> dict[str, list[tuple[dict[str, Any], Callable[[], Recommender]]]]:
    sims: dict[tuple[float, int, int | None], Any] = {}

    def since(days: int | None) -> int | None:
        return None if days is None else cutoff - days * popularity.DAY_MS

    def covis_model(c: dict[str, Any]) -> Recommender:
        key = (c["alpha"], c["neighbours"], since(c["train_days"]))
        if key not in sims:
            sims[key] = covis.similarity(data, cutoff, *key)
        return covis.fit(sims[key], c["history_length"], c["decay"])

    def bpr_model(c: dict[str, Any]) -> Recommender:
        if c["events"] == "core":
            rows = data.in_core
        else:  # users with at least two events in the period used
            period = data.ts < cutoff
            start = since(c["train_days"])
            if start is not None:
                period &= data.ts >= start
            rows = period & (np.bincount(data.user[period], minlength=data.n_users)[data.user] >= 2)
        vectors = bpr.train(data, cutoff, rows, c["factors"], c["reg"], c["iterations"])
        return bpr.fit(*vectors, data)

    def bind(factory: Callable[[dict[str, Any]], Recommender], c: dict[str, Any]) -> Callable[[], Recommender]:
        return lambda: factory(c)

    bpr_data: list[dict[str, Any]] = [
        {"events": "core", "train_days": None},
        {"events": "users_2plus", "train_days": None},
        {"events": "users_2plus", "train_days": 730},
    ]
    # extensions past the best corner of the main BPR grid
    bpr_extra: list[dict[str, Any]] = [
        bpr_data[2] | {"factors": 256, "reg": reg, "iterations": iterations}
        for reg, iterations in [(0.0005, 100), (0.002, 300), (0.0005, 300)]
    ]
    return {
        "popularity": [
            (c, bind(lambda c: popularity.fit(data, cutoff, c["days"]), c))
            for c in grid(days=[1, 3, 7, 14, 30, 60, 90, 365, None])
        ],
        "covisitation": [
            (c, bind(covis_model, c))
            for c in grid(
                alpha=[0.75, 0.85, 0.95, 1.0],
                neighbours=[200],
                history_length=[1, 3, 5],
                decay=[0.5, 0.8],
                train_days=[None, 730, 180],
            )
        ],
        "bpr": [
            (c, bind(bpr_model, c))
            for c in [d | g for d in bpr_data for g in grid(factors=[128, 256], reg=[0.002, 0.01], iterations=[100])]
            + bpr_extra
        ],
    }


def run(
    data: Data,
    out: Path,
    window: int,
    systems: list[str],
    tune_events: int,
    resamples: int,
    meta: dict[str, Any],
    frozen: Frozen | None = None,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    full = eval_set(data, window)
    sample = full.subset(tune_events)
    backfill = popularity_order(data, full.cutoff)
    tables = {}
    for system, options in candidates(data, full.cutoff).items():
        if system not in systems:
            continue
        started = time.time()
        tuning: list[dict[str, Any]] = []
        values: list[float] = []
        if frozen is None:
            for config, make in options:
                value = score_ndcg(make(), sample, backfill)
                tuning.append({"config": config, "ndcg@10": value})
                values.append(value)
                print(f"{system} {config}: ndcg@10={value:.5f} ({time.time() - started:.0f}s)", flush=True)
            best = int(np.argmax(values))
        else:
            chosen = frozen.read(f"val/summary_{system}.json")["config"]
            best = next(i for i, (config, _) in enumerate(options) if config == chosen)
        model = options[best][1]()
        scores = evaluate(model, full, backfill)
        tables[system] = ranks_table(full, scores)
        write_ranks(out / f"ranks_{system}.parquet", tables[system])
        if frozen is not None and window == WINDOWS["test"]:
            s1 = evaluate(model, all_catalogue(full), backfill)
            write_ranks(out / f"ranks_{system}_allcat.parquet", ranks_table(full, s1))
        slices = summarize(tables[system], resamples=resamples, **SLICES)
        summary = (
            {
                "system": system,
                "window": window,
                "config": options[best][0],
                "coverage@10": scores.coverage_at_10,
                "tuning_events": len(sample.rows),
                "tuning": tuning,
                "slices": slices,
                "seconds": round(time.time() - started),
            }
            | ({"refit": frozen.record()} if frozen else {})
            | meta
        )
        (out / f"summary_{system}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"{system}: {slices['all']['metrics']['ndcg@10']}", flush=True)
    pairs = [(a, "popularity") for a in tables if a != "popularity" and "popularity" in tables]
    if {"bpr", "covisitation"} <= set(tables):
        pairs.append(("covisitation", "bpr"))
    diffs = {f"{a} - {b}": compare(tables[a], tables[b], resamples=resamples, **SLICES) for a, b in pairs}
    (out / "differences.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with events.parquet and items.parquet (found if omitted)")
    ap.add_argument("--split", type=Path, help="split.json (next to the data folder if omitted)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", choices=list(WINDOWS), default="val", help="test and holdout refit frozen settings")
    ap.add_argument("--frozen", type=Path, help="results/<category> with the committed validation summaries")
    ap.add_argument("--systems", nargs="+", default=["popularity", "covisitation", "bpr"])
    ap.add_argument("--tune-events", type=int, default=20_000)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args()
    folder = args.data or next(Path("/kaggle/input").rglob("events.parquet")).parent
    split = json.loads((args.split or folder.parent / "split.json").read_text(encoding="utf-8"))
    meta = {"code_commit": commit_from_env()}
    if args.window != "val" and not args.frozen:
        ap.error("--frozen is needed for test and holdout")
    frozen = Frozen(args.frozen, args.window) if args.window != "val" else None
    data = load_data(folder, split)
    run(data, args.out, WINDOWS[args.window], args.systems, args.tune_events, args.resamples, meta, frozen)


if __name__ == "__main__":
    main()
