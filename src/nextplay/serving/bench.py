"""Latency of each serving stage, in process, on a synthetic catalogue.

    python -m nextplay.serving.bench --items 137000 --index exact --requests 300 --out results/serving/stages.json

Use --items 1600000 for the scale track (about 4 GB of memory with HNSW while the artifacts are built).
Run HNSW on Linux only: on macOS faiss and torch each bundle an OpenMP runtime and cannot share a process.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from nextplay.serving import artifacts


def percentiles(values: list[float]) -> dict[str, float]:
    a = np.asarray(values)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=int, default=137_000)
    ap.add_argument("--index", choices=["exact", "hnsw"], default="exact")
    ap.add_argument("--runtime", choices=["onnx", "torch"], default="onnx")
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        built = time.time()
        artifacts.synthetic(Path(tmp), args.items)
        engine = artifacts.load(Path(tmp), args.index, args.runtime)
        setup = time.time() - built
        rng = np.random.default_rng(1)
        stages: dict[str, list[float]] = {"retrieve_ms": [], "rank_ms": [], "total_ms": []}
        for i in range(args.requests + 20):
            history = rng.integers(0, args.items, rng.integers(2, 20)).tolist()
            started = time.perf_counter()
            _, timings = engine.recommend_timed(history, 1_700_000_000_000)
            total = (time.perf_counter() - started) * 1000
            if i >= 20:  # the first requests warm caches
                stages["total_ms"].append(total)
                for name in ("retrieve_ms", "rank_ms"):
                    stages[name].append(timings[name])
    report = {
        "items": args.items,
        "index": args.index,
        "runtime": args.runtime,
        **engine.load_stats,
        "requests": args.requests,
        "setup_seconds": setup,
        "stages": {name: percentiles(values) for name, values in stages.items()},
    }
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
