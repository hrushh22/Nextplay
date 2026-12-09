"""The pre-registered analysis (M7): test-window verdicts, sensitivity checks, drift, staleness and failure slices;
then, once, the A/B replay on the holdout.

    python -m nextplay.analysis test --out /kaggle/working      # after every test refit has run
    python -m nextplay.analysis holdout --out /kaggle/working   # after evals/holdout.lock, once

Rank files come from the refit jobs mounted under /kaggle/input: ranks_<system>[_s<seed>][_allcat].parquet in a
folder whose name contains "-test-" or "-holdout-". Their rows follow eval_set(data, window).rows, which is how they
are joined back to event times, item dates and user ids here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import stats as sp

from nextplay import abtest
from nextplay.baselines import SLICES
from nextplay.eval.metrics import METRICS, per_event, per_user
from nextplay.eval.protocol import Data, EvalSet, eval_set, load_data
from nextplay.eval.report import slice_values, summarize
from nextplay.eval.stats import RESAMPLES, bootstrap_means, holm, interval, p_value, verdict

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]
DAY_MS = 86_400_000
WINDOWS = {"test": 2, "holdout": 3}
RANKS = re.compile(r"^ranks_(?P<system>.+?)(?:_s(?P<seed>\d+))?(?P<allcat>_allcat)?$")
Q1 = ("two_stage", "sasrec", "all", "ndcg@10")  # A, B, slice, metric
Q2 = ("tiger", "twotower", "cold", "recall@50")
Q1_MARGIN = 0.05  # "matches": the 90% CI of A - B lies within ±5% of B's score
AB_CONTROL, AB_TREATMENT = "sasrec", "two_stage"
S2_END = "2023-05-01"  # holdout limited to 2023-03 and 2023-04
PRIOR_BUCKETS = (1, 2, 3, 5, 8, 16)
POPULARITY_BUCKETS = (1, 6, 51, 501)
BUCKET_RESAMPLES = 1_000  # descriptive tables only; the verdicts use the pre-registered 10,000


# ---------------------------------------------------------------- inputs


def find_ranks(root: Path, window: str) -> dict[str, list[pl.DataFrame]]:
    """system -> one table per seed; the all-catalogue (S1) variants are keyed '<system>_allcat'."""
    grouped: dict[str, list[tuple[int, pl.DataFrame]]] = defaultdict(list)
    for path in sorted(root.rglob("ranks_*.parquet")):
        if f"-{window}-" not in str(path.parent):
            continue
        match = RANKS.match(path.stem)
        if not match:
            continue
        key = match["system"] + ("_allcat" if match["allcat"] else "")
        grouped[key].append((int(match["seed"] or 0), pl.read_parquet(path)))
    return {key: [table for _, table in sorted(runs, key=lambda r: r[0])] for key, runs in grouped.items()}


def aligned(ranks: dict[str, list[pl.DataFrame]], es: EvalSet) -> None:
    """Every rank table must hold the window's evaluable events in eval-set order."""
    for name, runs in ranks.items():
        for table in runs:
            assert table.height == len(es.rows), f"{name}: {table.height} rows, eval set has {len(es.rows)}"
            assert np.array_equal(table["user"].to_numpy(), es.users), f"{name}: rows are not in eval-set order"


def subset(runs: Sequence[pl.DataFrame], mask: Bools) -> list[pl.DataFrame]:
    return [table.filter(pl.Series(mask)) for table in runs]


# ---------------------------------------------------------------- verdicts


def paired(a: Sequence[pl.DataFrame], b: Sequence[pl.DataFrame], part: str, metric: str, resamples: int) -> Floats:
    """Bootstrap samples of the per-user mean difference A - B on one slice and metric, and the observed value."""
    left, right = slice_values(a, **SLICES)[part], slice_values(b, **SLICES)[part]
    assert np.array_equal(left[0], right[0]), "systems were scored on different events"
    j = METRICS.index(metric)
    diff = left[1][:, j] - right[1][:, j]
    return np.concatenate([[diff.mean()], bootstrap_means(diff[:, None], resamples)[:, 0]])


def seed_std(runs: Sequence[pl.DataFrame], part: str, metric: str) -> float:
    values = [slice_values([run], **SLICES)[part][1][:, METRICS.index(metric)].mean() for run in runs]
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def verdicts(ranks: dict[str, list[pl.DataFrame]], resamples: int, suffix: str = "") -> dict[str, Any]:
    """Q1 and Q2 with Holm-Bonferroni across the two; both systems of both questions must be present."""
    questions = {"Q1": Q1, "Q2": Q2}
    found = {q: all(s + suffix in ranks for s in spec[:2]) for q, spec in questions.items()}
    if not all(found.values()):
        return {"complete": False, "missing": [q for q, ok in found.items() if not ok]}
    samples, out = {}, {}
    for q, (a, b, part, metric) in questions.items():
        samples[q] = paired(ranks[a + suffix], ranks[b + suffix], part, metric, resamples)
    p_values = {q: p_value(s[1:]) for q, s in samples.items()}
    rejected = dict(zip(p_values, holm(list(p_values.values())), strict=True))
    for q, (a, b, part, metric) in questions.items():
        observed, boot = float(samples[q][0]), samples[q][1:]
        base = slice_values(ranks[b + suffix], **SLICES)[part][1][:, METRICS.index(metric)].mean()
        margin = Q1_MARGIN * base if q == "Q1" else 0.0
        word = verdict(boot, observed, rejected[q], margin)
        if q == "Q2" and word == "matches":  # Q2 has no equivalence margin
            word = "inconclusive"
        lo, hi = interval(boot)
        lo90, hi90 = interval(boot, 0.90)
        out[q] = {
            "a": a,
            "b": b,
            "slice": part,
            "metric": metric,
            "a_mean": float(slice_values(ranks[a + suffix], **SLICES)[part][1][:, METRICS.index(metric)].mean()),
            "b_mean": float(base),
            "a_seed_std": seed_std(ranks[a + suffix], part, metric),
            "b_seed_std": seed_std(ranks[b + suffix], part, metric),
            "diff": observed,
            "ci95": [lo, hi],
            "ci90": [lo90, hi90],
            "p": p_values[q],
            "holm_rejected": rejected[q],
            "margin": margin,
            "verdict": word,
        }
    return {"complete": True, **out}


# ---------------------------------------------------------------- drift, staleness, failure slices


def event_table(data: Data, rows: Ints, cutoff: int, items: pl.DataFrame) -> dict[str, NDArray[Any]]:
    """Per evaluable event (rows into data, all at or after `cutoff`): quantities that need no model, for drift and
    slicing. Popularity counts only events before the cutoff, as a model fitted at the cutoff would."""
    counts = np.bincount(data.item[data.ts < cutoff], minlength=data.n_items)
    previous = data.ts[rows - 1]  # prior >= 1, and events are sorted by (user, ts)
    available = data.available_at[data.item[rows]]
    if "date_source" in items.columns:
        first_event = (items.sort("item")["date_source"] == "first_event").to_numpy()
    else:
        first_event = np.zeros(data.n_items, bool)
    return {
        "ts": data.ts[rows],
        "month": ((data.ts[rows] - cutoff) // (30 * DAY_MS)).astype(np.int64),
        "prior": data.prior[rows],
        "log_popularity": np.log1p(counts[data.item[rows]]).astype(np.float64),
        "popularity": counts[data.item[rows]],
        "item_age_days": np.clip((data.ts[rows] - available) / DAY_MS, 0, None).astype(np.float64),
        "gap_days": ((data.ts[rows] - previous) / DAY_MS).astype(np.float64),
        "cold": data.first_ts[rows] >= cutoff,
        "dated_by_first_event": first_event[data.item[rows]],
    }


def drift(tables: dict[str, dict[str, NDArray[Any]]]) -> dict[str, Any]:
    """Two-sample K-S statistic between consecutive windows for each event quantity, and the cold-event share."""
    names = list(tables)
    out: dict[str, Any] = {"cold_share": {n: float(np.mean(t["cold"])) for n, t in tables.items()}}
    for a, b in zip(names, names[1:], strict=False):
        pair = {}
        for column in ("prior", "log_popularity", "item_age_days", "gap_days"):
            result = sp.ks_2samp(tables[a][column], tables[b][column])
            pair[column] = {
                "ks": float(result.statistic),
                "p": float(result.pvalue),
                "median": [float(np.median(tables[a][column])), float(np.median(tables[b][column]))],
            }
        out[f"{a}->{b}"] = pair
    return out


def ndcg(runs: Sequence[pl.DataFrame], resamples: int) -> dict[str, float]:
    means = slice_values(runs, **SLICES)["all"][1][:, METRICS.index("ndcg@10")]
    lo, hi = interval(bootstrap_means(means, resamples)[:, 0])
    return {"mean": float(means.mean()), "lo": lo, "hi": hi}


def by_bucket(
    ranks: dict[str, list[pl.DataFrame]], groups: NDArray[Any], labels: Sequence[str], resamples: int
) -> dict[str, Any]:
    """NDCG@10 per system in each group of events, with the two-stage minus SASRec difference where both exist."""
    resamples = min(resamples, BUCKET_RESAMPLES)
    out: dict[str, Any] = {}
    for g, label in enumerate(labels):
        mask = groups == g
        if not mask.any():
            continue
        entry: dict[str, Any] = {"events": int(mask.sum())}
        for system, runs in ranks.items():
            if not system.endswith("_allcat"):
                entry[system] = ndcg(subset(runs, mask), resamples)
        if AB_TREATMENT in ranks and AB_CONTROL in ranks:
            s = paired(subset(ranks[AB_TREATMENT], mask), subset(ranks[AB_CONTROL], mask), "all", "ndcg@10", resamples)
            lo, hi = interval(s[1:])
            entry["two_stage - sasrec"] = {"diff": float(s[0]), "lo": lo, "hi": hi}
        out[label] = entry
    return out


def failure_slices(ranks: dict[str, list[pl.DataFrame]], events: dict[str, NDArray[Any]], resamples: int) -> Any:
    prior = np.digitize(events["prior"], PRIOR_BUCKETS[1:])
    prior_labels = [
        f"{lo}-{hi - 1}" if hi - lo > 1 else str(lo) for lo, hi in zip(PRIOR_BUCKETS, PRIOR_BUCKETS[1:], strict=False)
    ]
    prior_labels.append(f"{PRIOR_BUCKETS[-1]}+")
    popularity = np.digitize(events["popularity"], POPULARITY_BUCKETS)
    edges = (0, *POPULARITY_BUCKETS)
    pop_labels = ["cold (0)"] + [f"{lo}-{hi - 1}" for lo, hi in zip(edges[1:], edges[2:], strict=False)]
    pop_labels.append(f"{POPULARITY_BUCKETS[-1]}+")
    out: dict[str, Any] = {
        "history_length": by_bucket(ranks, prior, prior_labels, resamples),
        "target_popularity": by_bucket(ranks, popularity, pop_labels, resamples),
    }
    if AB_TREATMENT in ranks:  # two-stage rank -1: the target was outside the retrieved candidates
        missed = np.mean([run["rank"].to_numpy() < 0 for run in ranks[AB_TREATMENT]], axis=0) > 0.5
        out["retrieval"] = by_bucket(ranks, missed.astype(np.int64), ["target retrieved", "target missed"], resamples)
        out["retrieval_miss_share"] = float(missed.mean())
    return out


def staleness(ranks: dict[str, list[pl.DataFrame]], month: Ints, resamples: int) -> dict[str, Any]:
    """NDCG@10 by month since the training cutoff: how fast a model fitted once goes stale."""
    labels = [f"month {m + 1}" for m in range(int(month.max()) + 1)]
    return by_bucket(ranks, month, labels, resamples)


# ---------------------------------------------------------------- A/B replay


def user_metric(runs: Sequence[pl.DataFrame], mask: Bools | None = None, metric: str = "hit@10") -> tuple[Ints, Floats]:
    """Per-user mean of a metric over the selected events, seeds averaged per event first."""
    tables = list(runs) if mask is None else subset(runs, mask)
    values = np.mean([per_event(t["rank"].to_numpy())[:, METRICS.index(metric)] for t in tables], axis=0)
    ids, means = per_user(tables[0]["user"].to_numpy(), values[:, None])
    return ids, means[:, 0]


def peeking(values: Floats, arrival_day: Ints, simulations: int = 500, seed: int = 0, alpha: float = 0.05) -> Any:
    """Daily peeking on real per-user values with no true effect: users join on their first event's day, arms are
    re-drawn at random each simulation, and a Welch test is checked after every day."""
    order = np.argsort(arrival_day, kind="stable")
    values, days = values[order], arrival_day[order]
    looks = np.flatnonzero(np.diff(days, append=days[-1] + 1)) + 1  # users seen by the end of each day
    looks = looks[looks >= 20]
    rng = np.random.default_rng(seed)
    naive = corrected = 0
    for _ in range(simulations):
        arm = rng.random(len(values)) < 0.5
        stat = []
        for side in (arm, ~arm):
            n = np.cumsum(side)[looks - 1].astype(np.float64)
            s = np.cumsum(np.where(side, values, 0.0))[looks - 1]
            q = np.cumsum(np.where(side, values**2, 0.0))[looks - 1]
            mean = s / np.maximum(n, 1)
            var = np.maximum(q / np.maximum(n, 1) - mean**2, 0) * n / np.maximum(n - 1, 1)
            stat.append((mean, var / np.maximum(n, 1)))
        se = np.sqrt(stat[0][1] + stat[1][1])
        z = np.abs(stat[1][0] - stat[0][0]) / np.where(se > 0, se, np.inf)
        p = 2 * sp.norm.sf(z)
        naive += bool((p < alpha).any())
        corrected += bool((p < alpha / len(looks)).any())
    return {
        "looks": len(looks),
        "simulations": simulations,
        "naive": naive / simulations,
        "bonferroni": corrected / simulations,
    }


def ab_plan(ranks: dict[str, list[pl.DataFrame]], events: dict[str, NDArray[Any]], users_n: int) -> dict[str, Any]:
    """Planned on the test window before the holdout is scored: MDE with and without CUPED, A/A, peeking."""
    runs = ranks[AB_CONTROL]
    ids, y = user_metric(runs)
    half = events["month"] < 3  # CUPED covariate proxy: the same user's first three months vs the last three
    first_ids, first = user_metric(runs, half)
    last_ids, last = user_metric(runs, ~half)
    both, i, j = np.intersect1d(first_ids, last_ids, return_indices=True)
    rho = float(np.corrcoef(first[i], last[j])[0, 1]) if len(both) > 2 else 0.0
    sigma = float(y.std(ddof=1))
    first_day = pl.DataFrame({"user": runs[0]["user"], "day": events["ts"] // DAY_MS}).group_by("user").min()
    day = first_day.sort("user")["day"].to_numpy()
    return {
        "metric": "hit@10 per user, control policy (SASRec) on the test window",
        "users": int(len(ids)),
        "sigma": sigma,
        "planning_users_per_arm": users_n // 2,
        "mde": abtest.minimum_detectable_effect(sigma, max(users_n // 2, 2)),
        "cuped_correlation_proxy": rho,
        "mde_cuped": abtest.minimum_detectable_effect(sigma, max(users_n // 2, 2), correlation=rho),
        "aa_false_positive_rate": abtest.aa_false_positive_rate(y, resplits=1000),
        "peeking": peeking(y, day.astype(np.int64)),
    }


def replay(
    holdout: dict[str, list[pl.DataFrame]],
    test_control: Sequence[pl.DataFrame],
    user_ids: NDArray[Any],
    events: dict[str, NDArray[Any]],
    resamples: int,
) -> dict[str, Any]:
    """Each user sees one arm, decided by the pre-registered hash; per-user hit@10 over their holdout events."""
    s2 = events["ts"] < int(np.datetime64(S2_END, "ms").astype(np.int64))
    covariate_ids, covariate_values = user_metric(test_control)
    out: dict[str, Any] = {}
    for name, mask in (("all", None), ("S2: 2023-03 and 2023-04 only", s2)):
        ids, control_y = user_metric(holdout[AB_CONTROL], mask)
        ids_t, treatment_y = user_metric(holdout[AB_TREATMENT], mask)
        assert np.array_equal(ids, ids_t)
        arm = abtest.treated(list(user_ids[ids]))
        y = np.where(arm, treatment_y, control_y)
        covariate = np.full(len(ids), covariate_values.mean())
        known = np.isin(ids, covariate_ids)
        covariate[known] = covariate_values[np.searchsorted(covariate_ids, ids[known])]
        adjusted = abtest.cuped(y, covariate)
        srm = abtest.sample_ratio_p(int((~arm).sum()), int(arm.sum()))
        effects = {
            "welch": abtest.welch(y[~arm], y[arm]).__dict__,
            "bootstrap": abtest.bootstrap(y[~arm], y[arm], resamples=resamples).__dict__,
            "cuped_welch": abtest.welch(adjusted[~arm], adjusted[arm]).__dict__,
        }
        out[name] = {
            "users": {"control": int((~arm).sum()), "treatment": int(arm.sum())},
            "means": {"control": float(y[~arm].mean()), "treatment": float(y[arm].mean())},
            "srm_p": srm,
            "valid": srm >= 0.001,
            "covariate_coverage": float(known.mean()),
            "cuped_variance_ratio": float(adjusted.var(ddof=1) / y.var(ddof=1)),
            "effects": effects,
        }
    return out


# ---------------------------------------------------------------- runners


def lock_digest(root: Path) -> str | None:
    lock = root / "evals" / "holdout.lock"
    return hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None


def run_test(data: Data, items: pl.DataFrame, inputs: Path, out: Path, resamples: int, meta: dict[str, Any]) -> None:
    es = eval_set(data, WINDOWS["test"])
    ranks = find_ranks(inputs, "test")
    aligned(ranks, es)
    events = event_table(data, es.rows, es.cutoff, items)
    s3 = ~(events["cold"] & events["dated_by_first_event"])
    results: dict[str, Any] = {
        "window": "test",
        "systems": {name: len(runs) for name, runs in ranks.items()},
        "verdicts": verdicts(ranks, resamples),
        "sensitivity": {
            "S1 all-catalogue": verdicts(ranks, resamples, "_allcat"),
            "S3 no first-event-dated cold items": verdicts(
                {k: subset(v, s3) for k, v in ranks.items() if not k.endswith("_allcat")}, resamples
            ),
        },
    }
    summaries = {
        name: summarize(runs, resamples=resamples, **SLICES)
        for name, runs in ranks.items()
        if not name.endswith("_allcat")
    }
    validation = eval_set(data, 1)
    tail_start = validation.cutoff - 183 * DAY_MS
    tail = np.flatnonzero((data.ts >= tail_start) & (data.window == 0) & (data.prior >= 1))
    drift_tables = {
        "train (last 183 days)": event_table(data, tail, tail_start, items),
        "validation": event_table(data, validation.rows, validation.cutoff, items),
        "test": events,
    }
    (out / "verdicts.json").write_text(json.dumps(results | meta, indent=1) + "\n", encoding="utf-8")
    (out / "summaries_test.json").write_text(json.dumps(summaries, indent=1) + "\n", encoding="utf-8")
    extra = {
        "drift": drift(drift_tables),
        "staleness": staleness(ranks, events["month"], resamples),
        "failures": failure_slices(ranks, events, resamples),
    }
    if AB_CONTROL in ranks:
        extra["ab_plan"] = ab_plan(ranks, events, len(np.unique(es.users)))
    (out / "analysis_test.json").write_text(json.dumps(extra | meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(results["verdicts"], indent=1), flush=True)


def run_holdout(
    data: Data, items: pl.DataFrame, users: pl.DataFrame, inputs: Path, out: Path, resamples: int, meta: dict[str, Any]
) -> None:
    es = eval_set(data, WINDOWS["holdout"])
    ranks = find_ranks(inputs, "holdout")
    aligned(ranks, es)
    test = find_ranks(inputs, "test")
    test_es = eval_set(data, WINDOWS["test"])
    aligned({AB_CONTROL: test[AB_CONTROL]}, test_es)
    events = event_table(data, es.rows, es.cutoff, items)
    user_ids = users.sort("user")["user_id"].to_numpy()
    results = {
        "window": "holdout",
        "summaries": {
            n: summarize(r, resamples=resamples, **SLICES) for n, r in ranks.items() if not n.endswith("_allcat")
        },
        "ab_replay": replay(ranks, test[AB_CONTROL], user_ids, events, resamples),
        "drift": drift({"test": event_table(data, test_es.rows, test_es.cutoff, items), "holdout": events}),
    }
    (out / "ab_replay.json").write_text(json.dumps(results | meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(results["ab_replay"], indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("window", choices=list(WINDOWS))
    ap.add_argument("--frozen", type=Path, help="passed by the job runner with the packed settings; not needed here")
    ap.add_argument("--window", dest="window_flag", choices=list(WINDOWS), help="as passed by the job runner")
    ap.add_argument("--data", type=Path, help="folder with events/items/users parquet (found if omitted)")
    ap.add_argument("--inputs", type=Path, default=Path("/kaggle/input"), help="where the refit jobs' ranks are")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2], help="for evals/holdout.lock")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args()
    if args.window_flag and args.window_flag != args.window:
        raise SystemExit(f"window {args.window} but the job runner says {args.window_flag}")
    folder = args.data or next(args.inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    data = load_data(folder, split)
    items = pl.read_parquet(folder / "items.parquet")
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"), "holdout_lock_sha256": lock_digest(args.repo)}
    if args.window == "test":
        run_test(data, items, args.inputs, args.out, args.resamples, meta)
    else:
        if meta["holdout_lock_sha256"] is None:
            raise SystemExit("evals/holdout.lock is missing: the holdout is scored only after the lock is written")
        users = pl.read_parquet(folder / "users.parquet")
        run_holdout(data, items, users, args.inputs, args.out, args.resamples, meta)


if __name__ == "__main__":
    main()
