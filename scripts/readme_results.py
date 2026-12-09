"""Write the README results table from results/, and check it in CI.

    python scripts/readme_results.py          # rewrite the table
    python scripts/readme_results.py --check  # fail if the table, the rank files or a gate disagree

The check recomputes every mean from the stored per-event ranks, so no number in the README can drift from them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import polars as pl

from nextplay.baselines import SLICES
from nextplay.eval.metrics import METRICS
from nextplay.eval.report import slice_values

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/video_games"
README = ROOT / "README.md"
GATES = ROOT / "evals/gates.json"
START, END = "<!-- results:start -->", "<!-- results:end -->"
NAMES = {
    "popularity": "Popularity",
    "covisitation": "Co-visitation",
    "bpr": "BPR matrix factorisation",
    "twotower": "Two-tower (retrieval only, 3 seeds)",
    "sasrec": "SASRec (3 seeds)",
    "two_stage": "Two-stage: two-tower top 200 + DCN-v2 (3 seeds)",
}
FOLDERS = {"twotower": "twotower", "sasrec": "sasrec", "two_stage": "ranker"}  # every other system is in val/
COLUMNS = [("all", "ndcg@10"), ("all", "recall@50"), ("all", "recall@100"), ("cold", "recall@50")]


def folder(system: str) -> Path:
    return RESULTS / FOLDERS.get(system, "val")


def load() -> dict[str, dict[str, Any]]:
    summaries = {}
    for name in NAMES:
        path = folder(name) / f"summary_{name}.json"
        if path.exists():
            summaries[name] = json.loads(path.read_text(encoding="utf-8"))
    return summaries


def table(summaries: dict[str, dict[str, Any]]) -> str:
    head = "| System | NDCG@10 | Recall@50 | Recall@100 | Cold-item Recall@50 | Coverage@10 |"
    lines = [head, "|---|---|---|---|---|---|"]
    order = sorted(summaries, key=lambda s: summaries[s]["slices"]["all"]["metrics"]["ndcg@10"]["mean"])
    for system in order:
        s = summaries[system]
        cells = []
        for part, metric in COLUMNS:
            m = s["slices"][part]["metrics"][metric]
            cells.append(f"{m['mean']:.4f} [{m['lo']:.4f}, {m['hi']:.4f}]")
        lines.append(f"| {NAMES[system]} | " + " | ".join(cells) + f" | {s['coverage@10']:.2%} |")
    first = next(iter(summaries.values()))["slices"]
    note = (
        f"Validation window, Video_Games: {first['all']['events']:,} events from {first['all']['users']:,} users "
        f"({first['cold']['events']:,} on cold items). Means over users with 95% bootstrap intervals. "
        "Popularity, co-visitation, BPR and SASRec cannot recommend unseen items, so their cold-item recall is 0 by "
        "construction. "
        "The two-stage row ranks only the 200 retrieved candidates; targets outside them count as misses. "
        "Test and holdout are not scored yet."
    )
    return "\n".join([START, "", note, "", *lines, "", END])


def problems(summaries: dict[str, dict[str, Any]], readme: str) -> list[str]:
    found = []
    if table(summaries) not in readme:
        found.append("README results table is out of date: run python scripts/readme_results.py")
    for system, s in summaries.items():
        files = sorted(folder(system).glob(f"ranks_{system}_s*.parquet")) or [
            folder(system) / f"ranks_{system}.parquet"
        ]
        ranks = [pl.read_parquet(f) for f in files]
        for part, (_, means, events) in slice_values(ranks, **SLICES).items():
            stored = s["slices"].get(part)
            if stored is None:
                continue
            if stored["events"] != events:
                found.append(f"{system}/{part}: {events} events in ranks, {stored['events']} in summary")
            for j, metric in enumerate(METRICS):
                if abs(means[:, j].mean() - stored["metrics"][metric]["mean"]) > 1e-12:
                    found.append(f"{system}/{part}/{metric}: ranks and summary disagree")
    for system, floors in json.loads(GATES.read_text(encoding="utf-8")).items():
        for metric, floor in floors.items():
            value = summaries[system]["slices"]["all"]["metrics"][metric]["mean"]
            if value < floor:
                found.append(f"gate: {system} {metric} {value:.4f} is below {floor}")
    return found


def main() -> None:
    summaries = load()
    readme = README.read_text(encoding="utf-8")
    if "--check" in sys.argv:
        found = problems(summaries, readme)
        print("\n".join(found) or "results table, ranks and gates agree")
        sys.exit(1 if found else 0)
    before, _, rest = readme.partition(START)
    _, _, after = rest.partition(END)
    README.write_text(before + table(summaries) + after, encoding="utf-8")


if __name__ == "__main__":
    main()
