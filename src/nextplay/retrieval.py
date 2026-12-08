"""Train, tune and ablate the two-tower retriever on the validation window, then benchmark ANN indexes.

    python -m nextplay.retrieval --out results

Selection follows the pre-registration: temperature and training period by Recall@100; the ID-dropout rate by
cold-item Recall@50 among rates whose overall Recall@50 is within 5% of the best. The chosen setting and each
ablation are trained with 3 seeds.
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
from nextplay.eval.protocol import Data, EvalSet, Ints, eval_set, evaluate, load_data, popularity_order
from nextplay.eval.report import compare, ranks_table, slice_values, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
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
    def __init__(self, data: Data, text: NDArray[np.float32], monitor_events: int) -> None:
        self.data, self.text = data, text
        self.full: EvalSet = eval_set(data, 1)
        self.monitor = self.full.subset(monitor_events)
        self.backfill: Ints = popularity_order(data, self.full.cutoff)
        self.cache: dict[twotower.Config, tuple[pl.DataFrame, float, list[dict[str, float]], Any]] = {}

    def run(self, cfg: twotower.Config) -> tuple[pl.DataFrame, float, list[dict[str, float]], Any]:
        """(ranks on all validation events, coverage, training log, model)."""
        key = replace(cfg, name="twotower")
        if key not in self.cache:
            model, log = twotower.train(cfg, self.data, self.text, self.full.cutoff, self.monitor, self.backfill)
            scores = evaluate(twotower.recommender(model, self.data.available_at), self.full, self.backfill)
            self.cache[key] = (ranks_table(self.full, scores), scores.coverage_at_10, log, model)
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

    options = [replace(base, temperature=t, train_days=d) for t in (0.05, 0.1) for d in (base.train_days, None)]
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--split", type=Path)
    ap.add_argument("--text", type=Path, help="item_text.npy (found if omitted)")
    ap.add_argument("--baselines", type=Path, help="folder with baseline ranks (found if omitted)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--monitor-events", type=int, default=20_000)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((args.split or folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(args.text or next(inputs.rglob("item_text.npy"))).astype(np.float32)
    ranked = args.baselines or next(inputs.rglob("ranks_popularity.parquet")).parent
    baselines = {p.stem.removeprefix("ranks_"): pl.read_parquet(p) for p in sorted(ranked.glob("ranks_*.parquet"))}
    torch.set_num_threads(os.cpu_count() or 4)
    meta = {"code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"), "torch": torch.__version__}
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
