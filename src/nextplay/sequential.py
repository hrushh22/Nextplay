"""Tune SASRec on validation (NDCG@10), then train the chosen setting with 3 seeds.

    python -m nextplay.sequential --out results

A second round can continue from the first one's tuning record: it changes one setting at a time from the best so
far (WIDER), and retrains the seeds only if something beats the first round.

With --window test (or holdout) nothing is tuned: the setting in the committed validation summary is refit on the
events before the window, for a fixed number of epochs with no monitor on the scored window. The test window also
writes the all-catalogue sensitivity ranks (S1). Seeds run in parallel, one process per visible GPU.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from nextplay.baselines import SLICES
from nextplay.eval.protocol import Data, Recommender, all_catalogue, eval_set, evaluate, load_data, popularity_order
from nextplay.eval.report import compare, ranks_table, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.frozen import WINDOWS, Frozen, commit_from_env, epoch_record, is_allcat
from nextplay.models import sasrec
from nextplay.parallel import run_jobs, visible_devices

SEEDS = (0, 1, 2)
# Later rounds, each from the best so far. Round 2 tried dropout 0.1, train_days 730, dim 32 and train_days 365
# (dim 32 won); round 3, below, goes one step further because 32 was the smallest size tried.
WIDER: tuple[dict[str, Any], ...] = ({"dim": 16}, {"dropout": 0.1})


def train_fixed(
    cfg: sasrec.Config, data: Data, cutoff: int, epochs: int, device: str = "cpu"
) -> tuple[sasrec.SASRec, Recommender]:
    """Train exactly `epochs` epochs on events before the cutoff, with no monitor, and keep the last epoch."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    index, item_of = sasrec.vocabulary(data, cutoff)
    rows = sasrec.sequences(data, cutoff, cfg.length, cfg.train_days, index)
    lengths = np.array([len(r) for r in rows])
    model = sasrec.SASRec(cfg, len(item_of)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for epoch in range(epochs):
        losses = []
        model.train()
        order = np.lexsort((rng.random(len(rows)), lengths))
        batches = sasrec.make_batches(lengths, order, cfg.batch, cfg.max_positions)
        for b in rng.permutation(len(batches)):
            loss = sasrec.loss_for(model, sasrec.pad([rows[i] for i in batches[b]]).to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        print(f"sasrec seed {cfg.seed}: epoch {epoch}, loss {float(torch.stack(losses).mean()):.4g}", flush=True)
    return model, sasrec.recommender(model, index, item_of, device)


@dataclass
class SeedJob:
    cfg: sasrec.Config
    data: Data
    window: int
    monitor_events: int
    epochs: int | None  # None: early stopping on the monitor (validation); a count: refit
    allcat: bool = False


@dataclass
class SeedResult:
    state: dict[str, torch.Tensor]
    ranks: pl.DataFrame
    coverage: float
    allcat: pl.DataFrame | None = None


def seed_task(job: SeedJob, device: str) -> SeedResult:
    """Train one seed and score it on its window (and, for S1, on the all-catalogue rule)."""
    full = eval_set(job.data, job.window)
    backfill = popularity_order(job.data, full.cutoff)
    if job.epochs is None:
        model, _, recommend = sasrec.train(
            job.cfg, job.data, full.cutoff, full.subset(job.monitor_events), backfill, device
        )
    else:
        model, recommend = train_fixed(job.cfg, job.data, full.cutoff, job.epochs, device)
    scores = evaluate(recommend, full, backfill)
    every = ranks_table(full, evaluate(recommend, all_catalogue(full), backfill)) if job.allcat else None
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return SeedResult(state, ranks_table(full, scores), scores.coverage_at_10, every)


def refit(
    data: Data,
    out: Path,
    window: int,
    frozen: Frozen,
    others: dict[str, list[pl.DataFrame]],
    resamples: int,
    meta: dict[str, Any],
    devices: Sequence[str] = ("cpu",),
    seeds: tuple[int, ...] = SEEDS,
) -> None:
    """Refit the validation-chosen setting for the test or holdout window, one process per device."""
    out.mkdir(parents=True, exist_ok=True)
    summary = frozen.read("sasrec/summary_sasrec.json")
    chosen = sasrec.Config(**summary["config"])
    rule = epoch_record(summary, seeds, "ndcg@10")
    jobs = [
        SeedJob(replace(chosen, seed=s), data, window, 0, rule["epochs"][str(s)], window == WINDOWS["test"])
        for s in seeds
    ]
    results = run_jobs(seed_task, jobs, devices)
    for seed, result in zip(seeds, results, strict=True):
        write_ranks(out / f"ranks_sasrec_s{seed}.parquet", result.ranks)
        if result.allcat is not None:
            write_ranks(out / f"ranks_sasrec_s{seed}_allcat.parquet", result.allcat)
        torch.save({"config": chosen.to_json(), "state": result.state}, out / f"sasrec_s{seed}.pt")
    ranks = [r.ranks for r in results]
    summary_out = {
        "system": "sasrec",
        "window": window,
        "config": chosen.to_json(),
        "seeds": list(seeds),
        "coverage@10": float(np.mean([r.coverage for r in results])),
        "slices": summarize(ranks, resamples=resamples, **SLICES),
        "tuning": [],
        "refit": frozen.record() | {"epoch_rule": rule},
    } | meta
    (out / "summary_sasrec.json").write_text(json.dumps(summary_out, indent=1) + "\n", encoding="utf-8")
    diffs = {f"sasrec - {name}": compare(ranks, other, resamples=resamples, **SLICES) for name, other in others.items()}
    (out / "differences_sasrec.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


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
    devices: Sequence[str] | None = None,
) -> None:
    """Options left when `tuning_hours` have passed are skipped, so the seeds always get their time. Seeds not
    trained while tuning run in parallel, one process per device in `devices`."""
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
    todo = [replace(chosen, seed=s) for s in SEEDS if replace(chosen, seed=s) not in trained]
    jobs = [SeedJob(cfg, data, 1, monitor_events, None) for cfg in todo]
    trained_elsewhere = dict(zip(todo, run_jobs(seed_task, jobs, devices or [device]), strict=True))
    for seed in SEEDS:
        cfg = replace(chosen, seed=seed)
        if cfg in trained:
            model, recommend = trained[cfg]
            scores = evaluate(recommend, full, backfill)
            table, share, state = ranks_table(full, scores), scores.coverage_at_10, model.state_dict()
        else:
            result = trained_elsewhere[cfg]
            table, share, state = result.ranks, result.coverage, result.state
        ranks.append(table)
        coverage.append(share)
        write_ranks(out / f"ranks_sasrec_s{seed}.parquet", table)
        torch.save({"config": chosen.to_json(), "state": state}, out / f"sasrec_s{seed}.pt")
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
        if name in ("popularity", "covisitation", "twotower") and not is_allcat(path):
            grouped.setdefault(name, []).append(pl.read_parquet(path))
    return grouped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--split", type=Path)
    ap.add_argument("--others", type=Path, default=Path("/kaggle/input"), help="where other systems' ranks are")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", choices=list(WINDOWS), default="val", help="test and holdout refit frozen settings")
    ap.add_argument("--frozen", type=Path, help="results/<category> with the committed validation summaries")
    ap.add_argument("--monitor-events", type=int, default=20_000)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--tuning-hours", type=float, default=1.1)
    args = ap.parse_args()
    folder = args.data or next(Path("/kaggle/input").rglob("events.parquet")).parent
    split = json.loads((args.split or folder.parent / "split.json").read_text(encoding="utf-8"))
    devices = visible_devices()
    device = devices[0]
    base = sasrec.Config()
    options = [replace(base, dim=d, dropout=p) for d in (64, 128) for p in (0.2, 0.5)]
    meta = {"code_commit": commit_from_env(), "torch": torch.__version__, "device": device}
    data = load_data(folder, split)
    others = find_ranks(args.others)
    if args.window != "val":
        if not args.frozen:
            ap.error("--frozen is needed for test and holdout")
        frozen = Frozen(args.frozen, args.window)
        refit(data, args.out, WINDOWS[args.window], frozen, others, args.resamples, meta, devices)
        return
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
        devices,
    )


if __name__ == "__main__":
    main()
