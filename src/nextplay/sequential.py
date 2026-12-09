"""Tune SASRec on validation (NDCG@10), then train the chosen setting with 3 seeds.

    python -m nextplay.sequential --out results

A second round can continue from the first one's tuning record: it changes one setting at a time from the best so
far (WIDER), and retrains the seeds only if something beats the first round.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from nextplay.baselines import SLICES
from nextplay.eval.protocol import Data, Recommender, eval_set, evaluate, load_data, popularity_order
from nextplay.eval.report import compare, ranks_table, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.models import sasrec

SEEDS = (0, 1, 2)
# Later rounds, each from the best so far. Round 2 tried dropout 0.1, train_days 730, dim 32 and train_days 365
# (dim 32 won); round 3, below, goes one step further because 32 was the smallest size tried.
WIDER: tuple[dict[str, Any], ...] = ({"dim": 16}, {"dropout": 0.1})


def run(
    data: Data,
    out: Path,
    options: list[sasrec.Config],
    others: dict[str, list[pl.DataFrame]],
    monitor_events: int,
    resamples: int,
    meta: dict[str, Any],
    device: str = "cpu",
    tuning_hours: float = float("inf"),
    previous: tuple[dict[str, Any], ...] = (),
    changes: tuple[dict[str, Any], ...] = (),
) -> None:
    """Options left when `tuning_hours` have passed are skipped, so the seeds always get their time."""
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    full = eval_set(data, 1)
    monitor = full.subset(monitor_events)
    backfill = popularity_order(data, full.cutoff)
    tuning: list[dict[str, Any]] = list(previous)
    trained: dict[sasrec.Config, tuple[sasrec.SASRec, Recommender]] = {}

    def best() -> sasrec.Config:
        return sasrec.Config(**tuning[int(np.argmax([e["ndcg@10"] for e in tuning]))]["config"])

    def attempt(cfg: sasrec.Config) -> None:
        if any(sasrec.Config(**e["config"]) == cfg for e in tuning):
            return
        if trained and time.time() - started > tuning_hours * 3600:
            print(f"tuning time used up: skipping {cfg}", flush=True)
            return
        model, log, recommend = sasrec.train(cfg, data, full.cutoff, monitor, backfill, device)
        trained[cfg] = (model, recommend)
        score = max(e["ndcg@10"] for e in log)
        tuning.append({"config": cfg.to_json(), "ndcg@10": score, "epochs": log} | meta)
        (out / "tuning_sasrec.json").write_text(json.dumps(tuning, indent=1) + "\n", encoding="utf-8")

    for cfg in options:
        attempt(cfg)
    for change in changes:
        attempt(replace(best(), **change))
    chosen = best()
    if previous and chosen not in trained:
        print("nothing beat the earlier round: its seeds and results stand", flush=True)
        return

    ranks, coverage = [], []
    for seed in SEEDS:
        cfg = replace(chosen, seed=seed)
        if cfg in trained:
            model, recommend = trained[cfg]
        else:
            model, _, recommend = sasrec.train(cfg, data, full.cutoff, monitor, backfill, device)
        scores = evaluate(recommend, full, backfill)
        ranks.append(ranks_table(full, scores))
        coverage.append(scores.coverage_at_10)
        write_ranks(out / f"ranks_sasrec_s{seed}.parquet", ranks[-1])
        torch.save({"config": chosen.to_json(), "state": model.state_dict()}, out / f"sasrec_s{seed}.pt")
    summary = {
        "system": "sasrec",
        "window": 1,
        "config": chosen.to_json(),
        "seeds": list(SEEDS),
        "coverage@10": float(np.mean(coverage)),
        "slices": summarize(ranks, resamples=resamples, **SLICES),
        "tuning": tuning,
    } | meta
    (out / "summary_sasrec.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    diffs = {f"sasrec - {name}": compare(ranks, other, resamples=resamples, **SLICES) for name, other in others.items()}
    (out / "differences_sasrec.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


def find_ranks(folder: Path) -> dict[str, list[pl.DataFrame]]:
    """Rank files below `folder`, grouped by system (seeds together)."""
    grouped: dict[str, list[pl.DataFrame]] = {}
    for path in sorted(folder.rglob("ranks_*.parquet")):
        name = path.stem.removeprefix("ranks_").split("_s")[0]
        if name in ("popularity", "covisitation", "twotower"):
            grouped.setdefault(name, []).append(pl.read_parquet(path))
    return grouped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--split", type=Path)
    ap.add_argument("--others", type=Path, default=Path("/kaggle/input"), help="where other systems' ranks are")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--monitor-events", type=int, default=20_000)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--tuning-hours", type=float, default=1.1)
    args = ap.parse_args()
    folder = args.data or next(Path("/kaggle/input").rglob("events.parquet")).parent
    split = json.loads((args.split or folder.parent / "split.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = sasrec.Config()
    options = [replace(base, dim=d, dropout=p) for d in (64, 128) for p in (0.2, 0.5)]
    meta = {"code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"), "torch": torch.__version__, "device": device}
    data = load_data(folder, split)
    others = find_ranks(args.others)
    earlier = next(args.others.rglob("tuning_sasrec.json"), None)
    previous = tuple(json.loads(earlier.read_text(encoding="utf-8"))) if earlier else ()
    run(
        data,
        args.out,
        [] if previous else options,
        others,
        args.monitor_events,
        args.resamples,
        meta,
        device,
        args.tuning_hours,
        previous,
        WIDER if previous else (),
    )


if __name__ == "__main__":
    main()
