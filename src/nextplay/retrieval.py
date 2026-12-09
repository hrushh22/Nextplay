"""Train, tune and ablate the two-tower retriever on the validation window, then benchmark ANN indexes.

    python -m nextplay.retrieval --out results

Selection follows the pre-registration: temperature and training period by Recall@100; the ID-dropout rate by
cold-item Recall@50 among rates whose overall Recall@50 is within 5% of the best. The chosen setting and each
ablation are trained with 3 seeds.

With --window test (or holdout) nothing is tuned: the chosen setting and the ablations derived from it are refit on
the events before the window, for a fixed number of epochs with no monitor on the scored window (see
nextplay.frozen.epochs_for). The test window also writes the all-catalogue sensitivity ranks (S1).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray

from nextplay.baselines import SLICES
from nextplay.eval.metrics import METRICS
from nextplay.eval.protocol import Data, EvalSet, Ints, all_catalogue, eval_set, evaluate, load_data, popularity_order
from nextplay.eval.report import compare, ranks_table, slice_values, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.frozen import WINDOWS, Frozen, commit_from_env, epoch_record, is_allcat
from nextplay.models import twotower

SEEDS = (0, 1, 2)
DROPOUT_RATES = (0.0, 0.1, 0.3, 0.5)
OVERALL_TOLERANCE = 0.95


def mean_of(ranks: pl.DataFrame, part: str, metric: str) -> float:
    values = slice_values(ranks, **SLICES)[part][1]
    return float(values[:, METRICS.index(metric)].mean()) if len(values) else 0.0


def pick_dropout(results: dict[float, tuple[float, float]]) -> float:
    """results: rate -> (overall Recall@50, cold Recall@50). The pre-registered rule."""
    floor = OVERALL_TOLERANCE * max(overall for overall, _ in results.values())
    allowed = [rate for rate, (overall, _) in results.items() if overall >= floor]
    return max(allowed, key=lambda rate: results[rate][1])


class Experiment:
    """Trains and scores two-tower configs on one window. With `epochs` (seed -> count) it refits instead: exactly that
    many epochs, no monitor, and, with `allcat`, the all-catalogue ranks (S1) kept in `self.allcat`."""

    def __init__(
        self,
        data: Data,
        text: NDArray[np.float32],
        monitor_events: int,
        window: int = 1,
        epochs: dict[int, int] | None = None,
        allcat: bool = False,
    ) -> None:
        self.data, self.text = data, text
        self.full: EvalSet = eval_set(data, window)
        self.monitor = self.full.subset(monitor_events)
        self.backfill: Ints = popularity_order(data, self.full.cutoff)
        self.epochs, self.want_allcat = epochs, allcat
        self.cache: dict[twotower.Config, tuple[pl.DataFrame, float, list[dict[str, float]], Any]] = {}
        self.allcat: dict[twotower.Config, pl.DataFrame] = {}

    def run(self, cfg: twotower.Config) -> tuple[pl.DataFrame, float, list[dict[str, float]], Any]:
        """(ranks on all events of the window, coverage, training log, model)."""
        key = replace(cfg, name="twotower")
        if key not in self.cache:
            if self.epochs is None:
                model, log = twotower.train(cfg, self.data, self.text, self.full.cutoff, self.monitor, self.backfill)
            else:
                fixed = replace(cfg, max_epochs=self.epochs[cfg.seed])
                model, log = twotower.train(fixed, self.data, self.text, self.full.cutoff, None, self.backfill)
            scores = evaluate(twotower.recommender(model, self.data.available_at), self.full, self.backfill)
            self.cache[key] = (ranks_table(self.full, scores), scores.coverage_at_10, log, model)
            if self.want_allcat:
                every = all_catalogue(self.full)
                s1 = evaluate(twotower.recommender(model, every.data.available_at), every, self.backfill)
                self.allcat[key] = ranks_table(self.full, s1)
        return self.cache[key]


def run(
    data: Data,
    text: NDArray[np.float32],
    out: Path,
    base: twotower.Config,
    baselines: dict[str, pl.DataFrame],
    monitor_events: int,
    resamples: int,
    meta: dict[str, Any],
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ex = Experiment(data, text, monitor_events)
    tuning: list[dict[str, Any]] = []

    def note(stage: str, cfg: twotower.Config) -> tuple[float, float, float]:
        ranks, _, log, _ = ex.run(cfg)
        values = (
            mean_of(ranks, "all", "recall@100"),
            mean_of(ranks, "all", "recall@50"),
            mean_of(ranks, "cold", "recall@50"),
        )
        tuning.append(
            {
                "stage": stage,
                "config": cfg.to_json(),
                "recall@100": values[0],
                "recall@50": values[1],
                "cold_recall@50": values[2],
                "epochs": log,
            }
        )
        (out / "tuning_twotower.json").write_text(json.dumps(tuning, indent=1) + "\n", encoding="utf-8")
        return values

    options = [replace(base, temperature=t, train_days=d) for t in (0.1, 0.2) for d in (365, base.train_days)]
    best = max(options, key=lambda c: note("temperature_and_period", c)[0])
    rates = {r: note("id_dropout", replace(best, id_dropout=r))[1:] for r in DROPOUT_RATES}
    chosen = replace(best, id_dropout=pick_dropout(rates))

    variants = {
        "twotower": chosen,
        "no_text": replace(chosen, text=False),
        "no_logq": replace(chosen, logq=False),
    }
    if chosen.id_dropout > 0:
        variants["no_id_dropout"] = replace(chosen, id_dropout=0.0)
    seeds: dict[str, list[pl.DataFrame]] = {}
    for name, cfg in variants.items():
        runs = [ex.run(replace(cfg, seed=s, name=name)) for s in SEEDS]
        seeds[name] = [r[0] for r in runs]
        for s, ranks in zip(SEEDS, seeds[name], strict=True):
            write_ranks(out / f"ranks_{name}_s{s}.parquet", ranks)
        per_seed = [mean_of(r, "all", "ndcg@10") for r in seeds[name]]
        summary = {
            "system": name,
            "window": 1,
            "config": cfg.to_json(),
            "seeds": list(SEEDS),
            "seed_std_ndcg@10": float(np.std(per_seed, ddof=1)),
            "coverage@10": float(np.mean([r[1] for r in runs])),
            "slices": summarize(seeds[name], resamples=resamples, **SLICES),
            "tuning": tuning if name == "twotower" else [],
        } | meta
        (out / f"summary_{name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    diffs = {
        f"{a} - {b}": compare(seeds[a], other, resamples=resamples, **SLICES)
        for a, b, other in [("twotower", n, ranks) for n, ranks in baselines.items()]
        + [("twotower", n, seeds[n]) for n in variants if n != "twotower"]
    }
    (out / "differences_twotower.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")

    model = ex.run(replace(chosen, seed=0, name="twotower"))[3]
    torch.save({"config": chosen.to_json(), "state": model.state_dict()}, out / "twotower_s0.pt")
    items = model.all_items().numpy()
    np.save(out / "item_vectors.npy", items.astype(np.float16))
    sample = ex.full.subset(2000)
    queries = model.users(data, sample.rows).numpy()
    available = data.available_at < ex.full.cutoff
    with tempfile.TemporaryDirectory() as tmp:
        np.save(Path(tmp) / "items.npy", np.ascontiguousarray(items[available]))
        np.save(Path(tmp) / "queries.npy", np.ascontiguousarray(queries))
        args = [str(Path(tmp) / "items.npy"), str(Path(tmp) / "queries.npy"), str(out / "ann.json")]
        subprocess.run([sys.executable, "-m", "nextplay.ann", *args], check=True)
    report = json.loads((out / "ann.json").read_text(encoding="utf-8"))
    (out / "ann.json").write_text(json.dumps(report | meta, indent=1) + "\n", encoding="utf-8")


def refit(
    data: Data,
    text: NDArray[np.float32],
    out: Path,
    window: int,
    frozen: Frozen,
    baselines: dict[str, pl.DataFrame],
    resamples: int,
    meta: dict[str, Any],
    seeds: tuple[int, ...] = SEEDS,
) -> None:
    """Refit the validation-chosen two-tower setting (and its ablations) for the test or holdout window."""
    out.mkdir(parents=True, exist_ok=True)
    summary = frozen.read("twotower/summary_twotower.json")
    chosen = twotower.Config(**summary["config"])
    rule = epoch_record(summary, seeds, "recall@100")
    ex = Experiment(data, text, 0, window, {int(s): n for s, n in rule["epochs"].items()}, window == WINDOWS["test"])
    variants = {
        "twotower": chosen,
        "no_text": replace(chosen, text=False),
        "no_logq": replace(chosen, logq=False),
    }
    if chosen.id_dropout > 0:
        variants["no_id_dropout"] = replace(chosen, id_dropout=0.0)
    seed_ranks: dict[str, list[pl.DataFrame]] = {}
    for name, cfg in variants.items():
        runs = [ex.run(replace(cfg, seed=s, name=name)) for s in seeds]
        seed_ranks[name] = [r[0] for r in runs]
        for s, ranks in zip(seeds, seed_ranks[name], strict=True):
            write_ranks(out / f"ranks_{name}_s{s}.parquet", ranks)
            key = replace(cfg, seed=s, name="twotower")
            if key in ex.allcat:
                write_ranks(out / f"ranks_{name}_s{s}_allcat.parquet", ex.allcat[key])
        per_seed = [mean_of(r, "all", "ndcg@10") for r in seed_ranks[name]]
        result = {
            "system": name,
            "window": window,
            "config": cfg.to_json(),
            "seeds": list(seeds),
            "seed_std_ndcg@10": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            "coverage@10": float(np.mean([r[1] for r in runs])),
            "slices": summarize(seed_ranks[name], resamples=resamples, **SLICES),
            "tuning": [],
            "refit": frozen.record() | {"epoch_rule": rule},
        } | meta
        (out / f"summary_{name}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    diffs = {
        f"twotower - {name}": compare(seed_ranks["twotower"], other, resamples=resamples, **SLICES)
        for name, other in [(n, [r]) for n, r in baselines.items()]
        + [(n, seed_ranks[n]) for n in variants if n != "twotower"]
    }
    (out / "differences_twotower.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--split", type=Path)
    ap.add_argument("--text", type=Path, help="item_text.npy (found if omitted)")
    ap.add_argument("--baselines", type=Path, help="folder with baseline ranks (found if omitted)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", choices=list(WINDOWS), default="val", help="test and holdout refit frozen settings")
    ap.add_argument("--frozen", type=Path, help="results/<category> with the committed validation summaries")
    ap.add_argument("--monitor-events", type=int, default=20_000)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((args.split or folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(args.text or next(inputs.rglob("item_text.npy"))).astype(np.float32)
    ranked = args.baselines or next(inputs.rglob("ranks_popularity.parquet")).parent
    files = [p for p in sorted(ranked.glob("ranks_*.parquet")) if not is_allcat(p)]
    baselines = {p.stem.removeprefix("ranks_"): pl.read_parquet(p) for p in files}
    torch.set_num_threads(os.cpu_count() or 4)
    meta = {"code_commit": commit_from_env(), "torch": torch.__version__}
    if args.window != "val":
        if not args.frozen:
            ap.error("--frozen is needed for test and holdout")
        frozen = Frozen(args.frozen, args.window)
        refit(load_data(folder, split), text, args.out, WINDOWS[args.window], frozen, baselines, args.resamples, meta)
        return
    run(
        load_data(folder, split),
        text,
        args.out,
        twotower.Config(),
        baselines,
        args.monitor_events,
        args.resamples,
        meta,
    )


if __name__ == "__main__":
    main()
