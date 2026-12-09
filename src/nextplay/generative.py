"""Train semantic IDs and the TIGER decoder on the validation window, choose its settings, and score it.

    python -m nextplay.generative --out results

Selection follows the pre-registration: the model size by validation Recall@100 on a sample of events; the cold-item
mixing rate epsilon by cold-item Recall@50 among rates whose overall Recall@50 is within 5% of the best. The chosen
setting is trained with 3 seeds. The semantic IDs are trained once, on the text of items available before the
training cutoff, and are shared by all seeds. Also scored: the same models with no mixing (epsilon = 0).

Independent work (the tuning options, then the seeds) runs in parallel, one process per visible GPU.

With --window test (or holdout) nothing is tuned: the model size and epsilon come from the committed validation
results, the semantic IDs are retrained on items available before the new cutoff, and each seed trains for a fixed
number of epochs with no monitor on the scored window. The test window also scores the all-catalogue rule (S1), with
every catalogue item in the decoding trie, into ranks_<system>_s<seed>_allcat.parquet.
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
from numpy.typing import NDArray

from nextplay.baselines import SLICES
from nextplay.eval.metrics import METRICS
from nextplay.eval.protocol import (
    Data,
    EvalSet,
    Ints,
    all_catalogue,
    eval_set,
    evaluate,
    load_data,
    popularity_order,
)
from nextplay.eval.report import compare, ranks_table, slice_values, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.frozen import WINDOWS, Frozen, commit_from_env, epoch_record, is_allcat
from nextplay.models import rqvae, tiger, twotower
from nextplay.parallel import run_jobs, visible_devices

SEEDS = (0, 1, 2)
EPSILONS = (0.0, 0.05, 0.1, 0.2, 0.3)
OVERALL_TOLERANCE = 0.95


def mean_of(ranks: pl.DataFrame, part: str, metric: str) -> float:
    values = slice_values(ranks, **SLICES)[part][1]
    return float(values[:, METRICS.index(metric)].mean()) if len(values) else 0.0


def pick_epsilon(results: dict[float, tuple[float, float]]) -> float:
    """results: epsilon -> (overall Recall@50, cold Recall@50). The pre-registered rule."""
    floor = OVERALL_TOLERANCE * max(overall for overall, _ in results.values())
    allowed = [e for e, (overall, _) in results.items() if overall >= floor]
    return max(allowed, key=lambda e: results[e][1])


def code_report(ids: NDArray[np.int64], members: Ints, size: int) -> dict[str, Any]:
    """How the semantic IDs are used: distinct codes and perplexity per level, and ID collisions."""
    used = ids[members]
    levels = []
    for level in range(used.shape[1]):
        counts = np.bincount(used[:, level], minlength=size).astype(np.float64)
        p = counts[counts > 0] / counts.sum()
        levels.append({"distinct": int((counts > 0).sum()), "perplexity": float(np.exp(-(p * np.log(p)).sum()))})
    return {"items": int(len(members)), "levels": levels, "collisions": rqvae.collisions(used)}


@dataclass
class Tries:
    """The decoding tries: all items of the window's catalogue, and those with no event before the cutoff."""

    main: tiger.Trie
    cold: tiger.Trie | None


def make_tries(ids: NDArray[np.int64], items: Ints, seen: Ints, codes: int, device: str) -> Tries:
    cold_items = np.setdiff1d(items, seen)
    cold = tiger.Trie(ids, cold_items, codes, device) if len(cold_items) else None
    return Tries(tiger.Trie(ids, items, codes, device), cold)


def window_tries(data: Data, window: int, ids: NDArray[np.int64], codes: int, device: str) -> tuple[Tries, Tries]:
    """(tries under the protocol's availability rule, tries holding every catalogue item: sensitivity S1)."""
    cutoff, end = data.bounds[window]
    seen = np.unique(data.item[data.ts < cutoff])
    available = np.flatnonzero(data.available_at < end)
    return make_tries(ids, available, seen, codes, device), make_tries(
        ids, np.arange(data.n_items), seen, codes, device
    )


def beam(model: tiger.Tiger, tries: Tries, es: EvalSet) -> tuple[list[Ints], list[Ints] | None]:
    main = tiger.beam_lists(model, tries.main, es)
    return main, tiger.beam_lists(model, tries.cold, es) if tries.cold is not None else None


def rank_table(
    full: EvalSet, es: EvalSet, backfill: Ints, lists: tuple[list[Ints], list[Ints] | None], epsilon: float, width: int
) -> pl.DataFrame:
    """Ranks of `full`'s events, scored on `es` (the same events, possibly under another availability rule)."""
    return ranks_table(full, evaluate(tiger.blended(lists[0], lists[1], epsilon, width), es, backfill))


def train_fixed(
    cfg: tiger.Config, data: Data, ids: NDArray[np.int64], cutoff: int, epochs: int, device: str = "cpu"
) -> tuple[tiger.Tiger, list[dict[str, float]]]:
    """Train exactly `epochs` epochs on events before the cutoff, with no monitor, and keep the last epoch."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    rows = twotower.training_rows(data, cutoff, cfg.train_days)
    model = tiger.Tiger(cfg, ids).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    log: list[dict[str, float]] = []
    for epoch in range(epochs):
        started, losses = time.time(), []
        model.train()
        order = rng.permutation(rows)
        for start in range(0, len(order) - cfg.batch + 1, cfg.batch):
            batch = order[start : start + cfg.batch]
            loss = model.loss(
                tiger.history_matrix(data, batch, cfg.history).to(device), torch.from_numpy(data.item[batch]).to(device)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), "seconds": time.time() - started})
        print(f"{cfg.name} seed {cfg.seed}: " + ", ".join(f"{k} {v:.4g}" for k, v in log[-1].items()), flush=True)
    return model, log


@dataclass
class TigerJob:
    """One TIGER training, and optionally its scoring (a tuning option has no `epsilon`)."""

    cfg: tiger.Config
    data: Data
    ids: NDArray[np.int64]
    codes: int
    window: int
    monitor_events: int
    epochs: int | None = None  # None: early stopping on the monitor (validation); a count: refit
    epsilon: float | None = None  # set: also score, with and without mixing
    allcat: bool = False
    deadline: float | None = None  # a job that has not started by then is skipped, unless it is `first`
    first: bool = True


@dataclass
class TigerResult:
    state: dict[str, torch.Tensor]
    log: list[dict[str, float]]
    ranks: pl.DataFrame | None = None  # with epsilon
    ranks_no_eps: pl.DataFrame | None = None
    allcat: pl.DataFrame | None = None
    allcat_no_eps: pl.DataFrame | None = None


def tiger_task(job: TigerJob, device: str) -> TigerResult | None:
    if job.deadline is not None and not job.first and time.time() > job.deadline:
        print(f"tuning time used up: skipping {job.cfg}", flush=True)
        return None
    data = job.data
    full = eval_set(data, job.window)
    backfill = popularity_order(data, full.cutoff)
    tries, tries_all = window_tries(data, job.window, job.ids, job.codes, device)
    if job.epochs is None:
        model, log = tiger.train(
            job.cfg, data, job.ids, full.cutoff, tries.main, full.subset(job.monitor_events), backfill, device
        )
    else:
        model, log = train_fixed(job.cfg, data, job.ids, full.cutoff, job.epochs, device)
    result = TigerResult({k: v.detach().cpu() for k, v in model.state_dict().items()}, log)
    if job.epsilon is None:
        return result
    width = job.cfg.beam
    lists = beam(model, tries, full)
    result.ranks = rank_table(full, full, backfill, lists, job.epsilon, width)
    result.ranks_no_eps = rank_table(full, full, backfill, lists, 0.0, width)
    if job.allcat:
        every = all_catalogue(full)
        lists_all = beam(model, tries_all, every)
        result.allcat = rank_table(full, every, backfill, lists_all, job.epsilon, width)
        result.allcat_no_eps = rank_table(full, every, backfill, lists_all, 0.0, width)
    return result


def semantic_ids(
    data: Data, text: NDArray[np.float32], window: int, rq: rqvae.Config, out: Path, meta: dict[str, Any], device: str
) -> NDArray[np.int64]:
    """Train the RQ-VAE on the text of items available before the window's cutoff, assign IDs to every item, and
    write the code report."""
    cutoff, end = data.bounds[window]
    before = np.flatnonzero(data.available_at < cutoff)
    quantiser, rq_log = rqvae.train(rq, text[before], device)
    ids = rqvae.unique_ids(rqvae.assign(quantiser, text), rq.codes)
    available = np.flatnonzero(data.available_at < end)
    cold_items = np.setdiff1d(available, np.unique(data.item[data.ts < cutoff]))
    report = code_report(ids, available, rq.codes) | {
        "rqvae": rq.to_json(),
        "rqvae_log": rq_log[-1],
        "cold_items": len(cold_items),
    }
    (out / "semantic_ids.json").write_text(json.dumps(report | meta, indent=1) + "\n", encoding="utf-8")
    np.save(out / "semantic_ids.npy", ids.astype(np.int16))
    return ids


def finish(
    out: Path,
    window: int,
    chosen: tiger.Config,
    epsilon: float,
    seeds: tuple[int, ...],
    runs: dict[str, list[pl.DataFrame]],
    tuning: list[dict[str, Any]],
    others: dict[str, list[pl.DataFrame]],
    resamples: int,
    meta: dict[str, Any],
    extra: dict[str, Any],
) -> None:
    """The summaries of both systems and the paired differences, shared by validation and the refit."""
    for name, ranked in runs.items():
        summary = {
            "system": name,
            "window": window,
            "config": chosen.to_json(),
            "epsilon": epsilon if name == "tiger" else 0.0,
            "seeds": list(seeds),
            "seed_std_ndcg@10": float(np.std([mean_of(r, "all", "ndcg@10") for r in ranked], ddof=1))
            if len(ranked) > 1
            else 0.0,
            "slices": summarize(ranked, resamples=resamples, **SLICES),
            "tuning": tuning if name == "tiger" else [],
        } | (extra if name == "tiger" else {})
        (out / f"summary_{name}.json").write_text(json.dumps(summary | meta, indent=1) + "\n", encoding="utf-8")
    diffs = {
        f"tiger - {name}": compare(runs["tiger"], other, resamples=resamples, **SLICES)
        for name, other in (others | {"tiger_no_eps": runs["tiger_no_eps"]}).items()
    }
    (out / "differences_tiger.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


def write_seed(out: Path, seed: int, result: TigerResult, cfg: tiger.Config) -> None:
    """Rank files of one seed (the all-catalogue ones if scored), and seed 0's weights."""
    assert result.ranks is not None and result.ranks_no_eps is not None
    write_ranks(out / f"ranks_tiger_s{seed}.parquet", result.ranks)
    write_ranks(out / f"ranks_tiger_no_eps_s{seed}.parquet", result.ranks_no_eps)
    if result.allcat is not None and result.allcat_no_eps is not None:
        write_ranks(out / f"ranks_tiger_s{seed}_allcat.parquet", result.allcat)
        write_ranks(out / f"ranks_tiger_no_eps_s{seed}_allcat.parquet", result.allcat_no_eps)
    if seed == 0:
        torch.save({"config": cfg.to_json(), "state": result.state}, out / "tiger_s0.pt")


def run(
    data: Data,
    text: NDArray[np.float32],
    out: Path,
    rq: rqvae.Config,
    options: list[tiger.Config],
    others: dict[str, list[pl.DataFrame]],
    monitor_events: int,
    resamples: int,
    meta: dict[str, Any],
    device: str = "cpu",
    tuning_hours: float = float("inf"),
    epsilons: tuple[float, ...] = EPSILONS,
    seeds: tuple[int, ...] = SEEDS,
    devices: Sequence[str] | None = None,
) -> None:
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    devices = devices or [device]
    full = eval_set(data, 1)
    backfill = popularity_order(data, full.cutoff)
    ids = semantic_ids(data, text, 1, rq, out, meta, device)
    tries, _ = window_tries(data, 1, ids, rq.codes, device)

    tuning: list[dict[str, Any]] = []
    trained: dict[tiger.Config, dict[str, torch.Tensor]] = {}
    deadline = started + tuning_hours * 3600
    jobs = [
        TigerJob(cfg, data, ids, rq.codes, 1, monitor_events, None, None, False, deadline, i == 0)
        for i, cfg in enumerate(options)
    ]
    # one at a time on a single device, so the tuning record is written as it grows; all at once on several
    for batch in [jobs] if len(devices) > 1 else [[job] for job in jobs]:
        for job, result in zip(batch, run_jobs(tiger_task, batch, devices), strict=True):
            if result is None:
                continue
            trained[job.cfg] = result.state
            best = max(e["recall@100"] for e in result.log)
            tuning.append({"config": job.cfg.to_json(), "recall@100": best, "epochs": result.log})
            (out / "tuning_tiger.json").write_text(json.dumps(tuning, indent=1) + "\n", encoding="utf-8")
    chosen = max(
        trained,
        key=lambda c: max(e["recall@100"] for e in next(t for t in tuning if t["config"] == c.to_json())["epochs"]),
    )
    chosen_log = next(t for t in tuning if t["config"] == chosen.to_json())["epochs"]

    first_model = tiger.Tiger(chosen, ids).to(device)
    first_model.load_state_dict(trained[chosen])
    first_lists = beam(first_model, tries, full)
    sweep: dict[float, tuple[float, float]] = {}
    for epsilon in epsilons:
        ranks = rank_table(full, full, backfill, first_lists, epsilon, chosen.beam)
        sweep[epsilon] = (mean_of(ranks, "all", "recall@50"), mean_of(ranks, "cold", "recall@50"))
    epsilon = pick_epsilon(sweep)
    (out / "tuning_epsilon.json").write_text(
        json.dumps(
            {
                "sweep": {str(e): {"recall@50": a, "cold_recall@50": c} for e, (a, c) in sweep.items()},
                "chosen": epsilon,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )

    todo = [replace(chosen, seed=seed) for seed in seeds if seed != chosen.seed]
    seed_jobs = [TigerJob(cfg, data, ids, rq.codes, 1, monitor_events, None, epsilon) for cfg in todo]
    elsewhere = dict(zip(todo, run_jobs(tiger_task, seed_jobs, devices), strict=True))
    runs: dict[str, list[pl.DataFrame]] = {"tiger": [], "tiger_no_eps": []}
    seed_logs: dict[str, list[dict[str, float]]] = {}
    for seed in seeds:
        cfg = replace(chosen, seed=seed)
        if seed == chosen.seed:
            result = TigerResult(
                trained[chosen],
                chosen_log,
                rank_table(full, full, backfill, first_lists, epsilon, chosen.beam),
                rank_table(full, full, backfill, first_lists, 0.0, chosen.beam),
            )
        else:
            result = elsewhere[cfg]
        assert result is not None and result.ranks is not None and result.ranks_no_eps is not None
        runs["tiger"].append(result.ranks)
        runs["tiger_no_eps"].append(result.ranks_no_eps)
        seed_logs[str(seed)] = result.log
        write_seed(out, seed, result, cfg)
    finish(out, 1, chosen, epsilon, seeds, runs, tuning, others, resamples, meta, {"seed_logs": seed_logs})


def refit(
    data: Data,
    text: NDArray[np.float32],
    out: Path,
    rq: rqvae.Config,
    window: int,
    frozen: Frozen,
    others: dict[str, list[pl.DataFrame]],
    resamples: int,
    meta: dict[str, Any],
    devices: Sequence[str] = ("cpu",),
    seeds: tuple[int, ...] = SEEDS,
) -> None:
    """Refit the validation-chosen TIGER and epsilon for the test or holdout window."""
    out.mkdir(parents=True, exist_ok=True)
    summary = frozen.read("tiger/summary_tiger.json")
    epsilon = float(frozen.read("tiger/tuning_epsilon.json")["chosen"])
    chosen = tiger.Config(**summary["config"])
    rule = epoch_record(summary, seeds, "recall@100")
    ids = semantic_ids(data, text, window, rq, out, meta, devices[0])
    jobs = [
        TigerJob(
            replace(chosen, seed=s),
            data,
            ids,
            rq.codes,
            window,
            0,
            rule["epochs"][str(s)],
            epsilon,
            window == WINDOWS["test"],
        )
        for s in seeds
    ]
    results = run_jobs(tiger_task, jobs, devices)
    runs: dict[str, list[pl.DataFrame]] = {"tiger": [], "tiger_no_eps": []}
    for seed, result in zip(seeds, results, strict=True):
        assert result is not None and result.ranks is not None and result.ranks_no_eps is not None
        runs["tiger"].append(result.ranks)
        runs["tiger_no_eps"].append(result.ranks_no_eps)
        write_seed(out, seed, result, replace(chosen, seed=seed))
    extra = {"refit": frozen.record() | {"epoch_rule": rule, "rqvae": rq.to_json()}}
    finish(out, window, chosen, epsilon, seeds, runs, [], others, resamples, meta, extra)


def find_ranks(folder: Path) -> dict[str, list[pl.DataFrame]]:
    """Rank files below `folder`, grouped by system (seeds together)."""
    grouped: dict[str, list[pl.DataFrame]] = {}
    for path in sorted(folder.rglob("ranks_*.parquet")):
        name = (
            path.stem.removeprefix("ranks_").rsplit("_s", 1)[0]
            if "_s" in path.stem
            else path.stem.removeprefix("ranks_")
        )
        if name in ("popularity", "covisitation", "twotower", "sasrec") and not is_allcat(path):
            grouped.setdefault(name, []).append(pl.read_parquet(path))
    return grouped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--text", type=Path, help="item_text.npy (found if omitted)")
    ap.add_argument("--others", type=Path, default=Path("/kaggle/input"), help="where other systems' ranks are")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", choices=list(WINDOWS), default="val", help="test and holdout refit frozen settings")
    ap.add_argument("--frozen", type=Path, help="results/<category> with the committed validation results")
    ap.add_argument("--monitor-events", type=int, default=5_000)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--tuning-hours", type=float, default=2.0)
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(args.text or next(inputs.rglob("item_text.npy"))).astype(np.float32)
    devices = visible_devices()
    device = devices[0]
    base = tiger.Config()
    options = [base, replace(base, dim=256, heads=8, layers=4, feedforward=1024)]
    meta = {"code_commit": commit_from_env(), "torch": torch.__version__, "device": device}
    if args.window != "val":
        if not args.frozen:
            ap.error("--frozen is needed for test and holdout")
        frozen = Frozen(args.frozen, args.window)
        window = WINDOWS[args.window]
        data = load_data(folder, split)
        refit(
            data, text, args.out, rqvae.Config(), window, frozen, find_ranks(args.others), args.resamples, meta, devices
        )
        return
    run(
        load_data(folder, split),
        text,
        args.out,
        rqvae.Config(),
        options,
        find_ranks(args.others),
        args.monitor_events,
        args.resamples,
        meta,
        device,
        args.tuning_hours,
        devices=devices,
    )


if __name__ == "__main__":
    main()
