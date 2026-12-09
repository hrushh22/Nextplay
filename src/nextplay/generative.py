"""Train semantic IDs and the TIGER decoder on the validation window, choose its settings, and score it.

    python -m nextplay.generative --out results

Selection follows the pre-registration: the model size by validation Recall@100 on a sample of events; the cold-item
mixing rate epsilon by cold-item Recall@50 among rates whose overall Recall@50 is within 5% of the best. The chosen
setting is trained with 3 seeds. The semantic IDs are trained once, on the text of items available before the
training cutoff, and are shared by all seeds. Also scored: the same models with no mixing (epsilon = 0).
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
from numpy.typing import NDArray

from nextplay.baselines import SLICES
from nextplay.eval.metrics import METRICS
from nextplay.eval.protocol import Data, Ints, eval_set, evaluate, load_data, popularity_order
from nextplay.eval.report import compare, ranks_table, slice_values, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.models import rqvae, tiger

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
) -> None:
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    full = eval_set(data, 1)
    cutoff, end = full.cutoff, data.bounds[1][1]
    backfill = popularity_order(data, cutoff)
    monitor = full.subset(monitor_events)

    before = np.flatnonzero(data.available_at < cutoff)
    quantiser, rq_log = rqvae.train(rq, text[before], device)
    ids = rqvae.unique_ids(rqvae.assign(quantiser, text), rq.codes)
    available = np.flatnonzero(data.available_at < end)
    seen = np.unique(data.item[data.ts < cutoff])
    cold_items = np.setdiff1d(available, seen)
    report = code_report(ids, available, rq.codes) | {
        "rqvae": rq.to_json(),
        "rqvae_log": rq_log[-1],
        "cold_items": len(cold_items),
    }
    (out / "semantic_ids.json").write_text(json.dumps(report | meta, indent=1) + "\n", encoding="utf-8")
    np.save(out / "semantic_ids.npy", ids.astype(np.int16))

    trie = tiger.Trie(ids, available, rq.codes, device)
    cold_trie = tiger.Trie(ids, cold_items, rq.codes, device) if len(cold_items) else None

    def train_one(cfg: tiger.Config) -> tuple[tiger.Tiger, list[dict[str, float]]]:
        return tiger.train(cfg, data, ids, cutoff, trie, monitor, backfill, device)

    tuning: list[dict[str, Any]] = []
    trained: dict[tiger.Config, tiger.Tiger] = {}
    for cfg in options:
        if tuning and time.time() - started > tuning_hours * 3600:
            print(f"tuning time used up: skipping {cfg}", flush=True)
            continue
        model, log = train_one(cfg)
        trained[cfg] = model
        tuning.append({"config": cfg.to_json(), "recall@100": max(e["recall@100"] for e in log), "epochs": log})
        (out / "tuning_tiger.json").write_text(json.dumps(tuning, indent=1) + "\n", encoding="utf-8")
    chosen = max(
        trained,
        key=lambda c: max(e["recall@100"] for e in next(t for t in tuning if t["config"] == c.to_json())["epochs"]),
    )

    def lists(model: tiger.Tiger) -> tuple[list[Ints], list[Ints] | None]:
        main = tiger.beam_lists(model, trie, full)
        return main, tiger.beam_lists(model, cold_trie, full) if cold_trie is not None else None

    def score(main: list[Ints], cold: list[Ints] | None, epsilon: float, cfg: tiger.Config) -> pl.DataFrame:
        scores = evaluate(tiger.blended(main, cold, epsilon, cfg.beam), full, backfill)
        return ranks_table(full, scores)

    first_main, first_cold = lists(trained[chosen])
    sweep: dict[float, tuple[float, float]] = {}
    for epsilon in epsilons:
        ranks = score(first_main, first_cold, epsilon, chosen)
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

    runs: dict[str, list[pl.DataFrame]] = {"tiger": [], "tiger_no_eps": []}
    for seed in seeds:
        cfg = replace(chosen, seed=seed)
        model = trained[chosen] if seed == chosen.seed else train_one(cfg)[0]
        main, cold = (first_main, first_cold) if model is trained[chosen] else lists(model)
        runs["tiger"].append(score(main, cold, epsilon, cfg))
        runs["tiger_no_eps"].append(score(main, cold, 0.0, cfg))
        for name in runs:
            write_ranks(out / f"ranks_{name}_s{seed}.parquet", runs[name][-1])
        if seed == seeds[0]:
            torch.save({"config": cfg.to_json(), "state": model.state_dict()}, out / "tiger_s0.pt")
    for name, ranked in runs.items():
        summary = {
            "system": name,
            "window": 1,
            "config": chosen.to_json(),
            "epsilon": epsilon if name == "tiger" else 0.0,
            "seeds": list(seeds),
            "seed_std_ndcg@10": float(np.std([mean_of(r, "all", "ndcg@10") for r in ranked], ddof=1))
            if len(ranked) > 1
            else 0.0,
            "slices": summarize(ranked, resamples=resamples, **SLICES),
            "tuning": tuning if name == "tiger" else [],
        } | meta
        (out / f"summary_{name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    diffs = {
        f"tiger - {name}": compare(runs["tiger"], other, resamples=resamples, **SLICES)
        for name, other in (others | {"tiger_no_eps": runs["tiger_no_eps"]}).items()
    }
    (out / "differences_tiger.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


def find_ranks(folder: Path) -> dict[str, list[pl.DataFrame]]:
    """Rank files below `folder`, grouped by system (seeds together)."""
    grouped: dict[str, list[pl.DataFrame]] = {}
    for path in sorted(folder.rglob("ranks_*.parquet")):
        name = (
            path.stem.removeprefix("ranks_").rsplit("_s", 1)[0]
            if "_s" in path.stem
            else path.stem.removeprefix("ranks_")
        )
        if name in ("popularity", "covisitation", "twotower", "sasrec"):
            grouped.setdefault(name, []).append(pl.read_parquet(path))
    return grouped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--text", type=Path, help="item_text.npy (found if omitted)")
    ap.add_argument("--others", type=Path, default=Path("/kaggle/input"), help="where other systems' ranks are")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--monitor-events", type=int, default=5_000)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--tuning-hours", type=float, default=2.0)
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(args.text or next(inputs.rglob("item_text.npy"))).astype(np.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = tiger.Config()
    options = [base, replace(base, dim=256, heads=8, layers=4, feedforward=1024)]
    meta = {"code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"), "torch": torch.__version__, "device": device}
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
    )


if __name__ == "__main__":
    main()
