"""The multi-source system: candidates from two-tower, SASRec, co-visitation and popularity, reordered by DCN-v2.

    python -m nextplay.multisource --stage sasrec --out results   (step 1, GPUs: SASRec candidates)
    python -m nextplay.multisource --out results                  (step 2, CPUs: everything else)

Same design and leakage rule as the two-stage system (decisions.md #7, ranking.py). For a window with training
cutoff c, the ranker learns from the RANKER_DAYS before c, with every candidate source and item statistic fitted
only on data older than c - RANKER_DAYS (neural sources for a fixed number of epochs, the count chosen on
validation); the window is then scored with sources fitted on everything before c. Seed s uses seed s for the
two-tower, SASRec and the ranker.

Candidates: each source proposes its top DEPTH items (never an item the user has seen, nor one not yet available).
The CANDIDATES slots are filled by fixed quotas in the order of SOURCES, an item counting for the first source that
proposes it, and any slot left over (a short or overlapping list) is filled from the sources in the same order.
The quotas were chosen once, before any scoring, and are not tuned: the two-tower keeps half of the slots (it is
the two-stage system's own set, and the ranker's retrieval features come from it), SASRec, the strongest single
source, gets a quarter, and co-visitation and popularity an eighth each.

Features: the 16 of features.NAMES (with the two-tower score of every candidate, candidates sorted by it) plus, per
source, whether it proposes the item and the log of the item's rank in its list (MISSING when it does not).

The architecture is the one chosen for the two-stage system (summary_two_stage.json); no tuning is done here.
Seeds are independent, so each runs in its own process (one per GPU in step 1). To spare GPU hours, step 1 does
only what needs a GPU: it trains the SASRec for the ranker's events (at c - RANKER_DAYS, fixed epochs) and takes the
one for the scored window from the validation weights saved by sequential.py (same cutoff c, same seed). It writes
the top-DEPTH candidates of both to parquet; step 2 reads them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray

from nextplay import features
from nextplay.baselines import SLICES
from nextplay.eval.protocol import Data, EvalSet, Ints, eval_set, load_data, popularity_order
from nextplay.eval.report import compare, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES
from nextplay.models import covis, dcn, sasrec, twotower
from nextplay.ranking import CANDIDATES, RANKER_DAYS, Featurised, chosen_retriever, final_ranks, ranker_events

SEEDS = (0, 1, 2)
SOURCES = ("twotower", "sasrec", "covisitation", "popularity")
Floats = NDArray[np.float32]
QUOTAS = (100, 50, 25, 25)  # slots per source, in SOURCES order; sums to CANDIDATES
DEPTH = CANDIDATES  # how many items each source proposes
MISSING = float(np.log1p(1000.0))  # the log rank of an item a source does not propose
EXTRA = tuple(f"in_{s}" for s in SOURCES) + tuple(f"log_rank_{s}" for s in SOURCES)
NAMES = features.NAMES + EXTRA


@dataclass
class Settings:
    """What every source is fitted with, all from earlier results."""

    tower: twotower.Config
    tower_epochs: int  # epochs the two-tower runs when it has no monitor
    seq: sasrec.Config
    seq_epochs: int  # the same for SASRec
    covis: dict[str, Any]  # alpha, neighbours, history_length, decay, train_days
    popularity_days: int | None

    def to_json(self) -> dict[str, Any]:
        return {
            "twotower": self.tower.to_json(),
            "twotower_epochs": self.tower_epochs,
            "sasrec": self.seq.to_json(),
            "sasrec_epochs": self.seq_epochs,
            "covisitation": self.covis,
            "popularity_days": self.popularity_days,
        }


def allowed(items: Ints, history: Ints, ts: int, available_at: Ints) -> Ints:
    """Drop items the user has seen and items not yet in the catalogue."""
    keep = available_at[items] <= ts
    if len(history):
        keep &= ~np.isin(items, history)
    return items[keep]


def assemble(lists: list[Ints], quotas: tuple[int, ...], budget: int) -> Ints:
    """Fill `budget` slots from ranked lists: each takes its quota of items not yet chosen, then what is left over is
    filled from the lists in the same order."""
    chosen: list[int] = []
    seen: set[int] = set()
    for items, quota in zip(lists, quotas, strict=True):
        added = 0
        for item in items.tolist():
            if added >= quota:
                break
            if item not in seen:
                seen.add(item)
                chosen.append(item)
                added += 1
    for items in lists:
        for item in items.tolist():
            if len(chosen) >= budget:
                break
            if item not in seen:
                seen.add(item)
                chosen.append(item)
    if len(chosen) < budget:
        raise ValueError(f"the sources propose only {len(chosen)} distinct items, fewer than the {budget} wanted")
    return np.array(chosen[:budget], dtype=np.int64)


def positions(listed: Ints, candidates: Ints) -> Ints:
    """Rank of each candidate in `listed` (0 = first), -1 where it is not there."""
    out = np.full(len(candidates), -1, dtype=np.int64)
    if len(listed):
        order = np.argsort(listed)
        found = listed[order]
        k = np.minimum(np.searchsorted(found, candidates), len(found) - 1)
        hit = found[k] == candidates
        out[hit] = order[k[hit]]
    return out


def source_features(lists: list[list[Ints]], candidates: NDArray[np.int32]) -> NDArray[np.float32]:
    """(events, candidates, 2 * sources): an indicator per source, then the log rank in its list."""
    events, n = candidates.shape
    k = len(lists)
    out = np.zeros((events, n, 2 * k), np.float32)
    for s in range(k):
        for i in range(events):
            pos = positions(lists[s][i], candidates[i].astype(np.int64))
            out[i, :, s] = pos >= 0
            out[i, :, k + s] = np.where(pos >= 0, np.log1p(np.maximum(pos, 0)), MISSING)
    return out


def train_sasrec_fixed(cfg: sasrec.Config, data: Data, cutoff: int, epochs: int, device: str) -> sasrec.SASRec:
    """SASRec on events before `cutoff` for exactly `epochs`, with no monitor: sasrec.train needs one to stop."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    index, item_of = sasrec.vocabulary(data, cutoff)
    rows = sasrec.sequences(data, cutoff, cfg.length, cfg.train_days, index)
    lengths = np.array([len(r) for r in rows])
    model: sasrec.SASRec = sasrec.SASRec(cfg, len(item_of)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for epoch in range(epochs):
        model.train()
        order = np.lexsort((rng.random(len(rows)), lengths))
        batches = sasrec.make_batches(lengths, order, cfg.batch, cfg.max_positions)
        losses = []
        for b in rng.permutation(len(batches)):
            loss = sasrec.loss_for(model, sasrec.pad([rows[i] for i in batches[b]]).to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        print(f"sasrec base seed {cfg.seed}: epoch {epoch}, loss {float(torch.stack(losses).mean()):.4g}", flush=True)
    return model


@torch.no_grad()  # type: ignore[untyped-decorator]
def sasrec_ranked(
    model: sasrec.SASRec, cutoff: int, es: EvalSet, depth: int, device: str, chunk: int = 256
) -> tuple[list[Ints], list[Floats]]:
    """SASRec's top `depth` per event (best first, never seen or not-yet-available items) and their scores. The model
    must have been fitted on events before `cutoff`, which fixes its item vocabulary."""
    model.eval()
    index, item_of = sasrec.vocabulary(es.data, cutoff)
    available = torch.from_numpy(np.where(item_of >= 0, es.data.available_at[np.maximum(item_of, 0)], 0)).to(device)
    items: list[Ints] = []
    scored: list[Floats] = []
    for start in range(0, len(es.rows), chunk):
        rows = es.rows[start : start + chunk]
        histories = [index[es.history(start + r)[-model.cfg.length :]] for r in range(len(rows))]
        h = model(sasrec.pad(histories).to(device))
        last = torch.tensor([len(r) - 1 for r in histories], device=device)
        scores = h[torch.arange(len(rows), device=device), last] @ model.items.weight.T
        scores[:, : sasrec.UNK + 1] = float("-inf")
        ts = torch.from_numpy(es.data.ts[rows]).to(device)
        scores.masked_fill_(available.unsqueeze(0) > ts.unsqueeze(1), float("-inf"))
        for r in range(len(rows)):
            scores[r, torch.from_numpy(index[es.history(start + r)]).to(device)] = float("-inf")
        top = torch.topk(scores, min(depth, scores.shape[1] - 2), dim=1)
        values, picked = top.values.cpu().numpy(), top.indices.cpu().numpy()
        for r in range(len(rows)):
            keep = np.isfinite(values[r])
            items.append(item_of[picked[r]][keep])
            scored.append(values[r][keep])
    return items, scored


def write_candidates(path: Path, items: list[Ints], scores: list[Floats]) -> None:
    """One row per (event, proposed item), best first within an event; event = position in the event set."""
    counts = np.array([len(x) for x in items])
    pl.DataFrame(
        {
            "event": np.repeat(np.arange(len(items), dtype=np.int32), counts),
            "item": np.concatenate(items).astype(np.int32),
            "score": np.concatenate(scores).astype(np.float32),
        }
    ).write_parquet(path, compression="zstd")


def read_candidates(path: Path, events: int) -> list[Ints]:
    table = pl.read_parquet(path)
    event, item = table["event"].to_numpy(), table["item"].to_numpy().astype(np.int64)
    assert len(event) == 0 or event[-1] < events, f"{path} was written for more events than this run has"
    edges = np.searchsorted(event, np.arange(events + 1))
    return [item[edges[i] : edges[i + 1]] for i in range(events)]


def find(folder: Path, name: str) -> Path:
    found = sorted(folder.rglob(name))
    if not found:
        raise FileNotFoundError(f"{name} not found below {folder}")
    return found[0]


def sasrec_seed(
    data: Data,
    out: Path,
    seed: int,
    seq: sasrec.Config,
    epochs: int,
    weights: Path,
    *,
    window: int = 1,
    depth: int = DEPTH,
    train_events: int | None = 120_000,
    ranker_days: int = RANKER_DAYS,
    device: str = "cpu",
    meta: dict[str, Any] | None = None,
) -> None:
    """The GPU part of one seed. The SASRec for the ranker's events is trained here at c - ranker_days for a fixed
    number of epochs; the one for the scored window is the validation model saved by sequential.py (the same cutoff
    c, the same seed), loaded from `weights`. Writes sasrec_learn_s<seed>.parquet, sasrec_scored_s<seed>.parquet and
    sasrec_s<seed>.json (event counts, for checking against the later step)."""
    out.mkdir(parents=True, exist_ok=True)
    full = eval_set(data, window)
    cutoff = full.cutoff
    base_cutoff = cutoff - ranker_days * features.DAY_MS
    earlier = ranker_events(data, cutoff, ranker_days, train_events)
    cfg = replace(seq, seed=seed)
    older = train_sasrec_fixed(cfg, data, base_cutoff, epochs, device)
    write_candidates(out / f"sasrec_learn_s{seed}.parquet", *sasrec_ranked(older, base_cutoff, earlier, depth, device))
    del older
    saved = torch.load(weights, map_location=device)
    assert sasrec.Config(**saved["config"]) == cfg, "the saved SASRec was trained with other settings"
    newer = sasrec.SASRec(cfg, len(sasrec.vocabulary(data, cutoff)[1])).to(device)
    newer.load_state_dict(saved["state"])
    write_candidates(out / f"sasrec_scored_s{seed}.parquet", *sasrec_ranked(newer, cutoff, full, depth, device))
    record = {"seed": seed, "learn_events": len(earlier.rows), "scored_events": len(full.rows), "depth": depth}
    (out / f"sasrec_s{seed}.json").write_text(json.dumps(record | (meta or {}), indent=1) + "\n", encoding="utf-8")


@dataclass
class Sources:
    """The two-tower, co-visitation and popularity sources, fitted on events before one cutoff. SASRec's lists come
    from `sasrec_seed`."""

    data: Data
    cutoff: int
    tower: twotower.TwoTower
    covis: Any  # a Recommender
    popular: Ints

    @property
    def vectors(self) -> torch.Tensor:
        return self.tower.all_items()

    def lists(self, es: EvalSet, depth: int, sequential: list[Ints], chunk: int = 512) -> list[list[Ints]]:
        """Per source (in SOURCES order), per event: up to `depth` items, best first."""
        data = es.data
        items, scores = features.retrieve(self.tower, es, depth)
        tower = [items[i][np.isfinite(scores[i])].astype(np.int64) for i in range(len(es.rows))]
        co: list[Ints] = []
        popular: list[Ints] = []
        for start in range(0, len(es.rows), chunk):
            index = np.arange(start, min(start + chunk, len(es.rows)))
            for i, proposed in enumerate(self.covis(es, index), start):
                row = es.rows[i]
                co.append(allowed(proposed, es.history(i), int(data.ts[row]), data.available_at)[:depth])
        for i, row in enumerate(es.rows):
            history = es.history(i)
            head = self.popular[: 2 * depth + len(history)]
            popular.append(allowed(head, history, int(data.ts[row]), data.available_at)[:depth])
        return [tower, [s[:depth] for s in sequential], co, popular]

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def tower_scores(self, es: EvalSet, candidates: NDArray[np.int32], chunk: int = 512) -> NDArray[np.float32]:
        """The two-tower score of every candidate (also of those the two-tower did not propose)."""
        self.tower.eval()
        vectors = self.vectors
        out = np.zeros(candidates.shape, np.float32)
        for start in range(0, len(es.rows), chunk):
            users = self.tower.users(es.data, es.rows[start : start + chunk])
            picked = vectors[torch.from_numpy(candidates[start : start + chunk].astype(np.int64))]
            out[start : start + chunk] = torch.einsum("ud,und->un", users, picked).numpy()
        return out


def fit_sources(
    data: Data,
    text: NDArray[np.float32],
    cutoff: int,
    settings: Settings,
    seed: int,
    backfill: Ints,
    monitor: EvalSet | None = None,
) -> Sources:
    """Fit the CPU sources on events before `cutoff` only. With a monitor the two-tower stops early on it; without,
    it runs the fixed epoch count from `settings`."""
    tower_cfg = replace(settings.tower, seed=seed)
    if monitor is None:
        tower_cfg = replace(tower_cfg, max_epochs=settings.tower_epochs, name="base")
    tower, _ = twotower.train(tower_cfg, data, text, cutoff, monitor, backfill)
    c = settings.covis
    since = None if c["train_days"] is None else cutoff - c["train_days"] * features.DAY_MS
    similarity = covis.similarity(data, cutoff, c["alpha"], c["neighbours"], since)
    days = settings.popularity_days
    popular = popularity_order(data, cutoff, None if days is None else cutoff - days * features.DAY_MS)
    return Sources(data, cutoff, tower, covis.fit(similarity, c["history_length"], c["decay"]), popular)


def featurise(
    sources: Sources,
    table: features.ItemTable,
    es: EvalSet,
    sequential: list[Ints],
    quotas: tuple[int, ...] = QUOTAS,
    budget: int = CANDIDATES,
    depth: int = DEPTH,
) -> tuple[Featurised, NDArray[np.bool_]]:
    """Candidates and features of every event, and which sources propose each event's target (events, sources)."""
    lists = sources.lists(es, depth, sequential)
    chosen = np.stack(
        [assemble([lists[s][i] for s in range(len(SOURCES))], quotas, budget) for i in range(len(es.rows))]
    )
    candidates = chosen.astype(np.int32)
    scores = sources.tower_scores(es, candidates)
    order = np.argsort(-scores, axis=1, kind="stable")  # the retrieval features then read as a two-tower ranking
    candidates = np.take_along_axis(candidates, order, axis=1)
    scores = np.take_along_axis(scores, order, axis=1)
    base = features.build(es, table, candidates, scores)
    x = np.concatenate([base, source_features(lists, candidates)], axis=2)
    hits = np.stack([[bool((lists[s][i] == t).any()) for s in range(len(SOURCES))] for i, t in enumerate(es.targets)])
    return Featurised(es, candidates, x), hits


def recall_report(part: Featurised, hits: NDArray[np.bool_]) -> dict[str, float]:
    """Share of events whose target is proposed by each source, and is among the final candidates."""
    return {s: float(hits[:, k].mean()) for k, s in enumerate(SOURCES)} | {"union": float(part.labels.any(1).mean())}


def run_seed(
    data: Data,
    items: pl.DataFrame,
    text: NDArray[np.float32],
    out: Path,
    seed: int,
    settings: Settings,
    ranker: dcn.Config,
    candidates: Path,
    *,
    window: int = 1,
    quotas: tuple[int, ...] = QUOTAS,
    budget: int = CANDIDATES,
    depth: int = DEPTH,
    monitor_events: int = 20_000,
    train_events: int | None = 120_000,
    ranker_days: int = RANKER_DAYS,
    meta: dict[str, Any] | None = None,
) -> None:
    """The CPU part of one seed, with SASRec's candidates read from `candidates` (the output of `sasrec_seed`):
    ranks_multisource_s<seed>.parquet and seed_s<seed>.json in `out`."""
    out.mkdir(parents=True, exist_ok=True)
    full = eval_set(data, window)
    cutoff = full.cutoff
    base_cutoff = cutoff - ranker_days * features.DAY_MS
    backfill = popularity_order(data, cutoff)
    earlier = ranker_events(data, cutoff, ranker_days, train_events)
    counts = json.loads(find(candidates, f"sasrec_s{seed}.json").read_text(encoding="utf-8"))
    assert (counts["learn_events"], counts["scored_events"]) == (len(earlier.rows), len(full.rows)), (
        "the SASRec candidates were made for other events than these"
    )
    learn_seq = read_candidates(find(candidates, f"sasrec_learn_s{seed}.parquet"), len(earlier.rows))
    scored_seq = read_candidates(find(candidates, f"sasrec_scored_s{seed}.parquet"), len(full.rows))
    base_table = features.item_table(data, items, text, base_cutoff)
    table = features.item_table(data, items, text, cutoff)

    older = fit_sources(data, text, base_cutoff, settings, seed, backfill)
    learn, learn_hits = featurise(older, base_table, earlier, learn_seq, quotas, budget, depth)
    del older
    newer = fit_sources(data, text, cutoff, settings, seed, backfill, full.subset(monitor_events))
    scored, hits = featurise(newer, table, full, scored_seq, quotas, budget, depth)
    del newer

    part = learn.es.users % 10
    fit_on, stop, calibrate = learn.take(part >= 2), learn.take(part == 0), learn.take(part == 1)
    model, log = dcn.train(replace(ranker, seed=seed), fit_on.x, fit_on.labels, stop.x, stop.labels)
    logits = dcn.predict(model, scored.x)
    table_, coverage = final_ranks(scored, logits, backfill)
    write_ranks(out / f"ranks_multisource_s{seed}.parquet", table_)
    torch.save({"config": model.cfg.to_json(), "state": model.state_dict()}, out / f"dcn_multisource_s{seed}.pt")
    fitted = dcn.fit_calibrator(dcn.sigmoid(dcn.predict(model, calibrate.x)), calibrate.labels)
    raw = dcn.sigmoid(logits)
    record = {
        "seed": seed,
        "coverage@10": coverage,
        "ranker_events": len(earlier.rows),
        "ranker_epochs": log,
        "candidate_recall": recall_report(scored, hits),
        "ranker_candidate_recall": recall_report(learn, learn_hits),
        "group_auc": dcn.group_auc(logits, scored.labels),
        "before": dcn.calibration_report(raw, scored.labels),
        "after": dcn.calibration_report(fitted(raw), scored.labels),
        "config": {
            "sources": list(SOURCES),
            "quotas": list(quotas),
            "candidates": budget,
            "depth": depth,
            "settings": settings.to_json(),
            "ranker": ranker.to_json(),
            "features": list(NAMES),
        },
    } | (meta or {})
    (out / f"seed_s{seed}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def finish(
    out: Path,
    seeds: tuple[int, ...],
    compared: dict[str, list[pl.DataFrame]],
    window: int = 1,
    resamples: int = RESAMPLES,
    meta: dict[str, Any] | None = None,
) -> None:
    """summary_multisource.json and the differences, from the per-seed files of `run_seed`."""
    records = [json.loads((out / f"seed_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
    ranks = [pl.read_parquet(out / f"ranks_multisource_s{s}.parquet") for s in seeds]
    recall = {k: float(np.mean([r["candidate_recall"][k] for r in records])) for k in records[0]["candidate_recall"]}
    summary = {
        "system": "multisource",
        "window": window,
        "config": records[0]["config"],
        "seeds": list(seeds),
        "ranker_days": RANKER_DAYS,
        "ranker_events": records[0]["ranker_events"],
        "coverage@10": float(np.mean([r["coverage@10"] for r in records])),
        "candidate_recall": recall,
        "slices": summarize(ranks, resamples=resamples, **SLICES),
    } | (meta or {})
    (out / "summary_multisource.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (out / "multisource.json").write_text(json.dumps({"seeds": records}, indent=1) + "\n", encoding="utf-8")
    diffs = {
        f"multisource - {name}": compare(ranks, other, resamples=resamples, **SLICES)
        for name, other in compared.items()
    }
    (out / "differences_multisource.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


def run(
    data: Data,
    items: pl.DataFrame,
    text: NDArray[np.float32],
    out: Path,
    settings: Settings,
    ranker: dcn.Config,
    candidates: Path,
    compared: dict[str, list[pl.DataFrame]],
    *,
    seeds: tuple[int, ...] = SEEDS,
    resamples: int = RESAMPLES,
    meta: dict[str, Any] | None = None,
    **options: Any,
) -> None:
    """All seeds in this process."""
    for s in seeds:
        run_seed(data, items, text, out, s, settings, ranker, candidates, meta=meta, **options)
    finish(out, seeds, compared, options.get("window", 1), resamples, meta)


def chosen_sasrec(summary: dict[str, Any]) -> tuple[sasrec.Config, int]:
    """The tuned SASRec settings, and the epoch count of its best seed-0 run."""
    config = summary["config"]
    same = {k: v for k, v in config.items() if k != "seed"}
    for entry in summary["tuning"]:
        if {k: v for k, v in entry["config"].items() if k != "seed"} == same:
            best = max(entry["epochs"], key=lambda e: e["ndcg@10"])
            return sasrec.Config(**config), int(best["epoch"]) + 1
    raise ValueError("the chosen SASRec setting is not in its tuning record")


def find_ranks(folder: Path) -> dict[str, list[pl.DataFrame]]:
    """Rank files below `folder` for the systems worth comparing with, grouped by system (seeds together)."""
    grouped: dict[str, list[pl.DataFrame]] = {}
    for path in sorted(folder.rglob("ranks_*.parquet")):
        name = re.sub(r"_s\d+$", "", path.stem.removeprefix("ranks_"))
        if name in ("two_stage", "sasrec", "twotower", "covisitation", "popularity"):
            grouped.setdefault(name, []).append(pl.read_parquet(path))
    return grouped


def spawn(seeds: tuple[int, ...], slots: int, threads: int, gpu: bool) -> None:
    """One process per seed, `slots` at a time (each seeing one GPU when `gpu`), with this process's arguments.
    Raises if any of them fails."""
    waiting = list(seeds)
    running: dict[int, tuple[int, subprocess.Popen[bytes]]] = {}
    free = list(range(slots))
    failed = []
    while waiting or running:
        while waiting and free:
            slot, seed = free.pop(0), waiting.pop(0)
            command = [sys.executable, "-u", "-m", "nextplay.multisource", *sys.argv[1:]]
            command += ["--only-seed", str(seed), "--threads", str(threads)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(slot)) if gpu else dict(os.environ)
            running[seed] = (slot, subprocess.Popen(command, env=env))
        for seed, (slot, process) in list(running.items()):
            try:
                code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                continue
            del running[seed]
            free.append(slot)
            if code:
                failed.append(seed)
    if failed:
        raise RuntimeError(f"seeds {failed} failed")


def load_json(folder: Path | None, name: str) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(find(folder or Path("/kaggle/input"), name).read_text(encoding="utf-8"))
    return result


def sasrec_main(argv: list[str] | None = None) -> None:
    """Step 1, on GPUs (--stage sasrec): the SASRec candidates."""
    ap = argparse.ArgumentParser(description=sasrec_seed.__doc__)
    ap.add_argument("--stage", choices=["sasrec", "rank"], default="sasrec")
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--sasrec", type=Path, help="the sasrec-wide output: summary_sasrec.json, sasrec_s*.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", choices=["val"], default="val", help="test and holdout are scored only in M7")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--only-seed", type=int, help="run this one seed and stop (used by the per-GPU processes)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args(argv)
    seeds = tuple(args.seeds)
    gpus = torch.cuda.device_count()
    if args.only_seed is None and gpus >= 2 and len(seeds) > 1:
        spawn(seeds, min(gpus, len(seeds)), max(1, (os.cpu_count() or 4) // 2), True)
        return
    torch.set_num_threads(args.threads)
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    seq, epochs = chosen_sasrec(load_json(args.sasrec, "summary_sasrec.json"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = {"code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"), "torch": torch.__version__, "device": device}
    data = load_data(folder, split)
    for s in (args.only_seed,) if args.only_seed is not None else seeds:
        weights = find(args.sasrec or inputs, f"sasrec_s{s}.pt")
        sasrec_seed(data, args.out, s, seq, epochs, weights, device=device, meta=meta)


def main() -> None:
    """Step 2, on CPUs (--stage rank, the default), after step 1."""
    stage = argparse.ArgumentParser(add_help=False)
    stage.add_argument("--stage", choices=["sasrec", "rank"], default="rank")
    if stage.parse_known_args()[0].stage == "sasrec":
        return sasrec_main()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["sasrec", "rank"], default="rank")
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--text", type=Path, help="item_text.npy (found if omitted)")
    ap.add_argument("--retrieval", type=Path, help="folder with summary_twotower.json (found if omitted)")
    ap.add_argument("--sasrec", type=Path, help="folder with summary_sasrec.json (found if omitted)")
    ap.add_argument("--baselines", type=Path, help="folder with the baselines' summaries (found if omitted)")
    ap.add_argument("--ranker", type=Path, help="folder with summary_two_stage.json (found if omitted)")
    ap.add_argument("--candidates", type=Path, help="folder with step 1's sasrec_*_s*.parquet (found if omitted)")
    ap.add_argument("--others", type=Path, default=Path("/kaggle/input"), help="where other systems' ranks are")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", choices=["val"], default="val", help="test and holdout are scored only in M7")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--only-seed", type=int, help="run this one seed and stop (used by the per-seed processes)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--monitor-events", type=int, default=20_000)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    seeds = tuple(args.seeds)
    if args.only_seed is None and len(seeds) > 1:  # seeds are independent: one process each, two at a time
        workers = min(len(seeds), max(1, (os.cpu_count() or 4) // 2))
        spawn(seeds, workers, max(1, (os.cpu_count() or 4) // workers), False)
        finish(args.out, seeds, find_ranks(args.others), 1, args.resamples)
        return
    torch.set_num_threads(args.threads)
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(args.text or next(inputs.rglob("item_text.npy"))).astype(np.float32)
    tower, tower_epochs = chosen_retriever(load_json(args.retrieval, "summary_twotower.json"))
    seq, seq_epochs = chosen_sasrec(load_json(args.sasrec, "summary_sasrec.json"))
    covis_config = load_json(args.baselines, "summary_covisitation.json")["config"]
    popularity = load_json(args.baselines, "summary_popularity.json")["config"]["days"]
    ranker = dcn.Config(**load_json(args.ranker, "summary_two_stage.json")["config"]["ranker"])
    ranker = replace(ranker, hidden=tuple(ranker.hidden))
    settings = Settings(tower, tower_epochs, seq, seq_epochs, covis_config, popularity)
    meta = {"code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"), "torch": torch.__version__}
    data = load_data(folder, split)
    items = pl.read_parquet(folder / "items.parquet")
    candidates = args.candidates or inputs
    options: dict[str, Any] = {"monitor_events": args.monitor_events}
    if args.only_seed is not None:
        run_seed(data, items, text, args.out, args.only_seed, settings, ranker, candidates, meta=meta, **options)
        return
    run(
        data, items, text, args.out, settings, ranker, candidates, find_ranks(args.others),
        seeds=seeds, resamples=args.resamples, meta=meta, **options,
    )  # fmt: skip


if __name__ == "__main__":
    main()
