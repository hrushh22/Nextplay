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

With --window test (or holdout) nothing is tuned: the ranker architecture and the retriever come from the committed
validation summaries. The retrievers run a fixed number of epochs with no monitor on the scored window, and the
ranker keeps its own early stopping on the users of its training period with id % 10 == 0, which uses no label of the
scored window. The test window also writes the all-catalogue sensitivity ranks (S1) and `llm_candidates.parquet`, the
200 candidates and DCN scores of 2,000 sampled users' first test events, for the LLM-reranker experiment.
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
from nextplay.eval.protocol import Data, EvalSet, Scores, all_catalogue, eval_set, finalize, load_data, popularity_order
from nextplay.eval.report import compare, ranks_table, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.frozen import WINDOWS, Frozen, commit_from_env, epoch_record, is_allcat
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


def export_candidates(
    part: Featurised, logits: NDArray[np.float32], out: Path, n: int = 2000, length: int = 20
) -> None:
    """Write the LLM-reranker input: `n` users sampled uniformly (seed 0) from those with an evaluable event in the
    window, each one's first such event, with its 200 candidates in retrieval order and the DCN scores."""
    es = part.es
    users = es.users  # rows are sorted by (user, time), so a user's first evaluable event comes first
    first = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    rows = first[np.sort(np.random.default_rng(0).choice(len(first), min(n, len(first)), replace=False))]
    pl.DataFrame(
        {
            "user": users[rows],
            "row": rows,
            "target": es.targets[rows],
            "candidates": part.candidates[rows].astype(np.int64).tolist(),
            "dcn_scores": logits[rows].astype(np.float64).tolist(),
            "history": [es.history(int(i))[-length:].tolist() for i in rows],
            "prior": es.prior[rows],
            "cold": es.cold[rows],
        }
    ).write_parquet(out / "llm_candidates.parquet", compression="zstd")


@dataclass
class Refit:
    """What a test or holdout run takes from the validation results instead of tuning."""

    frozen: Frozen
    ranker: dcn.Config
    rule: dict[str, Any]  # the epoch rule record: counts and rules per seed for the scored retrievers
    allcat: bool = False  # also score the all-catalogue rule (S1)
    export: bool = False  # also write llm_candidates.parquet
    ablations: bool = True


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
    refit: Refit | None = None,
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

    def stage(s: int) -> tuple[Featurised, Featurised, Featurised | None]:
        """(ranker training events, scored window, scored window under S1 if wanted) for retriever seed s."""
        cfg = replace(retriever, seed=s)
        base_cfg = replace(cfg, max_epochs=base_epochs, name="base")
        base, _ = twotower.train(base_cfg, data, text, base_cutoff, None, backfill)
        learn = featurise(base, base_table, earlier, n_candidates)
        if refit is None:
            model, _ = twotower.train(cfg, data, text, cutoff, full.subset(monitor_events), backfill)
        else:
            fixed = replace(cfg, max_epochs=refit.rule["epochs"][str(s)])
            model, _ = twotower.train(fixed, data, text, cutoff, None, backfill)
        every = featurise(model, table, all_catalogue(full), n_candidates) if refit and refit.allcat else None
        return learn, featurise(model, table, full, n_candidates), every

    def split(learn: Featurised) -> tuple[Featurised, Featurised, Featurised]:
        part = learn.es.users % 10
        return learn.take(part >= 2), learn.take(part == 0), learn.take(part == 1)

    def fit(cfg: dcn.Config, fit_on: Featurised, stop: Featurised, columns: list[int]) -> tuple[dcn.DCNv2, list[Any]]:
        return dcn.train(cfg, only(fit_on.x, columns), fit_on.labels, only(stop.x, columns), stop.labels)

    cache: dict[int, tuple[Featurised, Featurised, Featurised | None]] = {}
    if refit is None:
        cache = {seeds[0]: stage(seeds[0])}
        learn, scored, _ = cache[seeds[0]]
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
    else:
        chosen = refit.ranker

    variants = {"two_stage": every}
    if refit is None or refit.ablations:
        variants |= {
            f"no_{group}": [i for i in every if features.NAMES[i] not in names]
            for group, names in features.GROUPS.items()
        }
    ranks: dict[str, list[pl.DataFrame]] = {name: [] for name in (*variants, "retrieval_only")}
    coverage: dict[str, list[float]] = {name: [] for name in ranks}
    calibration: list[dict[str, Any]] = []

    def record(name: str, part: Featurised, logits: NDArray[np.float32]) -> None:
        table_, share = final_ranks(part, logits, backfill)
        ranks[name].append(table_)
        coverage[name].append(share)

    for s in seeds:
        learn, scored, scored_all = cache.pop(s) if s in cache else stage(s)
        fit_on, stop, calibrate = split(learn)
        found = float(scored.labels.any(axis=1).mean())
        record("retrieval_only", scored, -scored.x[..., features.NAMES.index("log_rank")])
        if scored_all is not None:
            by_rank = -scored_all.x[..., features.NAMES.index("log_rank")]
            write_ranks(
                out / f"ranks_retrieval_only_s{s}_allcat.parquet", final_ranks(scored_all, by_rank, backfill)[0]
            )
        for name, columns in variants.items():
            model, _ = fit(replace(chosen, seed=s), fit_on, stop, columns)
            logits = dcn.predict(model, only(scored.x, columns))
            record(name, scored, logits)
            write_ranks(out / f"ranks_{name}_s{s}.parquet", ranks[name][-1])
            if name != "two_stage":
                continue
            if scored_all is not None:
                every_logits = dcn.predict(model, scored_all.x)
                write_ranks(
                    out / f"ranks_two_stage_s{s}_allcat.parquet", final_ranks(scored_all, every_logits, backfill)[0]
                )
            if refit is not None and refit.export and s == seeds[0]:
                export_candidates(scored, logits, out)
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
        summary = (
            {
                "system": name,
                "window": window,
                "config": {"retriever": retriever.to_json(), "ranker": chosen.to_json(), "candidates": n_candidates},
                "seeds": list(seeds),
                "ranker_days": ranker_days,
                "ranker_events": len(earlier.rows),
                "coverage@10": float(np.mean(coverage[name])),
                "slices": summarize(runs, resamples=resamples, **SLICES),
            }
            | ({"refit": refit.frozen.record() | {"epoch_rule": refit.rule}} if refit else {})
            | meta
        )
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
    ap.add_argument("--window", choices=list(WINDOWS), default="val", help="test and holdout refit frozen settings")
    ap.add_argument("--frozen", type=Path, help="results/<category> with the committed validation summaries")
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(args.text or next(inputs.rglob("item_text.npy"))).astype(np.float32)
    baselines = args.baselines or next(inputs.rglob("ranks_popularity.parquet"), inputs / "none").parent
    files = [p for p in sorted(baselines.glob("ranks_*.parquet")) if not is_allcat(p)]
    compared = {p.stem.removeprefix("ranks_"): [pl.read_parquet(p)] for p in files}
    torch.set_num_threads(os.cpu_count() or 4)
    meta = {"code_commit": commit_from_env(), "torch": torch.__version__}
    items = pl.read_parquet(folder / "items.parquet")
    if args.window != "val":
        if not args.frozen:
            ap.error("--frozen is needed for test and holdout")
        frozen = Frozen(args.frozen, args.window)
        summary = frozen.read("twotower/summary_twotower.json")
        retriever, epochs = chosen_retriever(summary)
        saved = frozen.read("ranker/summary_two_stage.json")["config"]["ranker"]
        refit = Refit(
            frozen,
            dcn.Config(**{**saved, "hidden": tuple(saved["hidden"])}),
            epoch_record(summary, SEEDS, "recall@100"),
            allcat=args.window == "test",
            export=args.window == "test",
            ablations=args.window == "test",
        )
        window = WINDOWS[args.window]
        run(
            load_data(folder, split),
            items,
            text,
            args.out,
            retriever,
            epochs,
            dcn.Config(),
            compared,
            window=window,
            meta=meta,
            refit=refit,
        )
        return
    retrieval = args.retrieval or next(inputs.rglob("summary_twotower.json")).parent
    retriever, epochs = chosen_retriever(json.loads((retrieval / "summary_twotower.json").read_text(encoding="utf-8")))
    run(load_data(folder, split), items, text, args.out, retriever, epochs, dcn.Config(), compared, meta=meta)


if __name__ == "__main__":
    main()
