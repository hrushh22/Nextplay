"""Paired per-user differences between two systems whose rank files sit in different results folders.

    python scripts/compare.py results/video_games/ranker two_stage results/video_games/sasrec sasrec \
        --out results/video_games/comparisons/two_stage-sasrec_val.json

Seeds are averaged per event first, as in every summary. Both systems must have been scored on the same events.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from nextplay.baselines import SLICES
from nextplay.eval.report import compare
from nextplay.eval.stats import RESAMPLES


def ranks(folder: Path, system: str) -> list[pl.DataFrame]:
    files = sorted(folder.glob(f"ranks_{system}_s*.parquet")) or [folder / f"ranks_{system}.parquet"]
    return [pl.read_parquet(f) for f in files]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder_a", type=Path)
    ap.add_argument("system_a")
    ap.add_argument("folder_b", type=Path)
    ap.add_argument("system_b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args()
    a, b = ranks(args.folder_a, args.system_a), ranks(args.folder_b, args.system_b)
    result = {
        "a": {"system": args.system_a, "folder": str(args.folder_a), "seeds": len(a)},
        "b": {"system": args.system_b, "folder": str(args.folder_b), "seeds": len(b)},
        "differences": compare(a, b, resamples=args.resamples, **SLICES),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for part, metrics in result["differences"].items():
        m = metrics["ndcg@10"]
        print(f"{part:>6} NDCG@10 {args.system_a} - {args.system_b}: {m['diff']:+.4f} [{m['lo']:+.4f}, {m['hi']:+.4f}]")


if __name__ == "__main__":
    main()
