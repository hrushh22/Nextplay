"""The two-stage system: two-tower retrieval of 200 candidates, reordered by DCN-v2.

    python -m nextplay.ranking --out results

For a window with training cutoff c:
  - the ranker learns from the events in the RANKER_DAYS before c, using candidates and features from a retriever
    and item statistics fitted only on data older than that;
  - the window is then scored with a retriever and item statistics fitted on everything before c.
So the ranker never learns from scores a retriever gives to events it was trained on. The older retriever runs a
fixed number of epochs (taken from tuning), so the ranker's labels do not choose when it stops either.

Within the ranker's events, users are split by id: most train the ranker, one tenth stops it early, one tenth fits
the calibrator. The architecture is chosen by NDCG@10 on a fixed sample of validation events. Seed s uses
two-tower seed s and ranker seed s.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray

from nextplay import features
from nextplay.baselines import SLICES
from nextplay.eval.protocol import Data, EvalSet, Scores, eval_set, finalize, load_data, popularity_order
from nextplay.eval.report import compare, ranks_table, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.models import dcn, twotower

SEEDS = (0, 1, 2)
CANDIDATES = 200
RANKER_DAYS = 183
ARCHITECTURES = ((1, (64, 32)), (2, (64, 32)), (3, (64, 32)), (2, (128, 64)))


@dataclass
class Featurised:
    es: EvalSet
    candidates: NDArray[np.int32]
    x: NDArray[np.float32]

    @property
    def labels(self) -> NDArray[np.bool_]:
        return np.asarray(self.candidates == self.es.targets[:, None], dtype=np.bool_)

    def take(self, mask: NDArray[np.bool_]) -> Featurised:
        es = EvalSet(self.es.data, self.es.window, self.es.rows[mask])
        return Featurised(es, self.candidates[mask], self.x[mask])


def featurise(model: twotower.TwoTower, table: features.ItemTable, es: EvalSet, n: int) -> Featurised:
    candidates, scores = features.retrieve(model, es, n)
    return Featurised(es, candidates, features.build(es, table, candidates, scores))


def ranker_events(data: Data, cutoff: int, days: int, limit: int | None = None) -> EvalSet:
    """Events with a history in the `days` before the cutoff, as a window of their own (number 0)."""
    start = cutoff - days * features.DAY_MS
    own = replace(data, bounds={**data.bounds, 0: (start, cutoff)})
    es = EvalSet(own, 0, np.flatnonzero((data.ts >= start) & (data.ts < cutoff) & (data.prior >= 1)))
    return es if limit is None else es.subset(limit)


def final_ranks(
    part: Featurised, logits: NDArray[np.float32], backfill: NDArray[np.int64]
) -> tuple[pl.DataFrame, float]:
    """Reorder each event's candidates, apply the shared protocol, record the target's rank. Also coverage@10."""
    es = part.es
    data = es.data
    ordered = np.take_along_axis(part.candidates, np.argsort(-logits, axis=1, kind="stable"), axis=1).astype(np.int64)
    rank = np.full(len(es.rows), -1, dtype=np.int64)
    top10 = np.zeros(data.n_items, bool)
    for i, row in enumerate(es.rows):
        top = finalize(ordered[i], es.history(i), int(data.ts[row]), data.available_at, backfill)
        top10[top[:10]] = True
        hit = np.flatnonzero(top == data.item[row])
        if len(hit):
            rank[i] = hit[0]
    catalogue = int((data.available_at < data.bounds[es.window][1]).sum())
    coverage = float(top10.sum()) / max(catalogue, 1)
    return ranks_table(es, Scores(rank, coverage)), coverage


def only(x: NDArray[np.float32], columns: list[int]) -> NDArray[np.float32]:
    return np.ascontiguousarray(x[..., columns])


def run(
    data: Data,
    items: pl.DataFrame,
    text: NDArray[np.float32],
    out: Path,
    retriever: twotower.Config,
    base_epochs: int,
    ranker: dcn.Config,
    compared: dict[str, list[pl.DataFrame]],
    *,
    window: int = 1,
    seeds: tuple[int, ...] = SEEDS,
    architectures: tuple[tuple[int, tuple[int, ...]], ...] = ARCHITECTURES,
    monitor_events: int = 20_000,
    train_events: int | None = 120_000,
    ranker_days: int = RANKER_DAYS,
    n_candidates: int = CANDIDATES,
    resamples: int = RESAMPLES,
    meta: dict[str, Any] | None = None,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = meta or {}
    full = eval_set(data, window)
    cutoff = full.cutoff
    base_cutoff = cutoff - ranker_days * features.DAY_MS
    backfill = popularity_order(data, cutoff)
    earlier = ranker_events(data, cutoff, ranker_days, train_events)
    base_table = features.item_table(data, items, text, base_cutoff)
    table = features.item_table(data, items, text, cutoff)
    every = list(range(len(features.NAMES)))

    def stage(s: int) -> tuple[Featurised, Featurised]:
        """(ranker training events, scored window) for retriever seed s."""
        cfg = replace(retriever, seed=s)
        base_cfg = replace(cfg, max_epochs=base_epochs, name="base")
        base, _ = twotower.train(base_cfg, data, text, base_cutoff, None, backfill)
        learn = featurise(base, base_table, earlier, n_candidates)
        model, _ = twotower.train(cfg, data, text, cutoff, full.subset(monitor_events), backfill)
        return learn, featurise(model, table, full, n_candidates)

    def split(learn: Featurised) -> tuple[Featurised, Featurised, Featurised]:
        part = learn.es.users % 10
        return learn.take(part >= 2), learn.take(part == 0), learn.take(part == 1)

    def fit(cfg: dcn.Config, fit_on: Featurised, stop: Featurised, columns: list[int]) -> tuple[dcn.DCNv2, list[Any]]:
        return dcn.train(cfg, only(fit_on.x, columns), fit_on.labels, only(stop.x, columns), stop.labels)

    cache = {seeds[0]: stage(seeds[0])}
    learn, scored = cache[seeds[0]]
    fit_on, stop, _ = split(learn)
    sample = np.isin(scored.es.rows, full.subset(monitor_events).rows)
    tuning: list[dict[str, Any]] = []
    for cross, hidden in architectures:
        cfg = replace(ranker, cross=cross, hidden=hidden, seed=seeds[0])
        model, log = fit(cfg, fit_on, stop, every)
        score = dcn.ndcg10(dcn.predict(model, scored.x[sample]), scored.labels[sample])
        tuning.append({"config": cfg.to_json(), "sample_ndcg@10": score, "epochs": log})
        print(f"ranker cross={cross} hidden={hidden}: {score:.4f}", flush=True)
        (out / "tuning_ranker.json").write_text(json.dumps(tuning, indent=1) + "\n", encoding="utf-8")
    pick = max(range(len(architectures)), key=lambda i: tuning[i]["sample_ndcg@10"])
    chosen = replace(ranker, cross=architectures[pick][0], hidden=architectures[pick][1])

    variants = {"two_stage": every} | {
        f"no_{group}": [i for i in every if features.NAMES[i] not in names] for group, names in features.GROUPS.items()
    }
    ranks: dict[str, list[pl.DataFrame]] = {name: [] for name in (*variants, "retrieval_only")}
    coverage: dict[str, list[float]] = {name: [] for name in ranks}
    calibration: list[dict[str, Any]] = []

    def record(name: str, part: Featurised, logits: NDArray[np.float32]) -> None:
        table_, share = final_ranks(part, logits, backfill)
        ranks[name].append(table_)
        coverage[name].append(share)

    for s in seeds:
        learn, scored = cache.pop(s) if s in cache else stage(s)
        fit_on, stop, calibrate = split(learn)
        found = float(scored.labels.any(axis=1).mean())
        record("retrieval_only", scored, -scored.x[..., features.NAMES.index("log_rank")])
        for name, columns in variants.items():
            model, _ = fit(replace(chosen, seed=s), fit_on, stop, columns)
            logits = dcn.predict(model, only(scored.x, columns))
            record(name, scored, logits)
            write_ranks(out / f"ranks_{name}_s{s}.parquet", ranks[name][-1])
            if name != "two_stage":
                continue
            torch.save({"config": model.cfg.to_json(), "state": model.state_dict()}, out / f"dcn_s{s}.pt")
            fitted = dcn.fit_calibrator(dcn.sigmoid(dcn.predict(model, calibrate.x)), calibrate.labels)
            raw = dcn.sigmoid(logits)
            calibration.append(
                {
                    "seed": s,
                    "target_in_candidates": found,
                    "group_auc": dcn.group_auc(logits, scored.labels),
                    "retrieval_group_auc": dcn.group_auc(
                        -scored.x[..., features.NAMES.index("log_rank")], scored.labels
                    ),
                    "before": dcn.calibration_report(raw, scored.labels),
                    "after": dcn.calibration_report(fitted(raw), scored.labels),
                }
            )
        (out / "ranker.json").write_text(json.dumps({"seeds": calibration} | meta, indent=1) + "\n", encoding="utf-8")

    for name, runs in ranks.items():
        summary = {
            "system": name,
            "window": window,
            "config": {"retriever": retriever.to_json(), "ranker": chosen.to_json(), "candidates": n_candidates},
            "seeds": list(seeds),
            "ranker_days": ranker_days,
            "ranker_events": len(earlier.rows),
            "coverage@10": float(np.mean(coverage[name])),
            "slices": summarize(runs, resamples=resamples, **SLICES),
        } | meta
        (out / f"summary_{name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    others = compared | {name: runs for name, runs in ranks.items() if name != "two_stage"}
    diffs = {
        f"two_stage - {name}": compare(ranks["two_stage"], runs, resamples=resamples, **SLICES)
        for name, runs in others.items()
    }
    (out / "differences_two_stage.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


def chosen_retriever(summary: dict[str, Any]) -> tuple[twotower.Config, int]:
    """The tuned two-tower settings, and the epoch count its best seed-0 run used."""
    config = summary["config"]
    cfg = twotower.Config(**config)
    same = {k: v for k, v in config.items() if k not in ("name", "seed")}
    for entry in summary["tuning"]:
        if {k: v for k, v in entry["config"].items() if k not in ("name", "seed")} == same:
            best = max(entry["epochs"], key=lambda e: e["recall@100"])
            return cfg, int(best["epoch"]) + 1
    raise ValueError("the chosen two-tower setting is not in its tuning record")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--text", type=Path, help="item_text.npy (found if omitted)")
    ap.add_argument("--retrieval", type=Path, help="folder with summary_twotower.json (found if omitted)")
    ap.add_argument("--baselines", type=Path, help="folder with baseline ranks (found if omitted)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(args.text or next(inputs.rglob("item_text.npy"))).astype(np.float32)
    retrieval = args.retrieval or next(inputs.rglob("summary_twotower.json")).parent
    retriever, epochs = chosen_retriever(json.loads((retrieval / "summary_twotower.json").read_text(encoding="utf-8")))
    baselines = args.baselines or next(inputs.rglob("ranks_popularity.parquet")).parent
    compared = {p.stem.removeprefix("ranks_"): [pl.read_parquet(p)] for p in sorted(baselines.glob("ranks_*.parquet"))}
    torch.set_num_threads(os.cpu_count() or 4)
    meta = {"code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"), "torch": torch.__version__}
    items = pl.read_parquet(folder / "items.parquet")
    run(load_data(folder, split), items, text, args.out, retriever, epochs, dcn.Config(), compared, meta=meta)


if __name__ == "__main__":
    main()
