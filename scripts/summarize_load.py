"""Turn locust's CSV files (one run per user count) into one table of throughput against latency.

python scripts/summarize_load.py results/serving results/serving/load.json [health.json [load.md]]

health.json is the service's /health reply (index build time and memory); load.md is a Markdown table of the runs.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any


def markdown(runs: list[dict[str, Any]], health: dict[str, Any] | None) -> str:
    lines = ["| users | req/s | p50 ms | p95 ms | p99 ms | failures |", "|---:|---:|---:|---:|---:|---:|"]
    lines += [
        f"| {r['users']} | {r['requests_per_second']:.1f} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} "
        f"| {r['failures']} |"
        for r in runs
        if r["endpoint"] == "/recommend"
    ]
    if health:
        lines += [
            "",
            f"Items: {health.get('items')}. Index build: {float(health.get('index_build_seconds', 0)):.1f} s. "
            f"Index memory: {float(health.get('index_bytes', 0)) / 2**20:.0f} MiB. "
            f"Process RSS: {float(health.get('rss_bytes', 0)) / 2**20:.0f} MiB.",
        ]
    return "\n".join(lines) + "\n"


def main(folder: Path, out: Path, health: Path | None = None, table: Path | None = None) -> None:
    runs: list[dict[str, Any]] = []
    for path in sorted(folder.glob("load_u*_stats.csv"), key=lambda p: int(p.stem.split("_")[1][1:])):
        users = int(path.stem.split("_")[1][1:])
        with path.open(encoding="utf-8") as f:
            rows = {r["Name"]: r for r in csv.DictReader(f)}
        for name in ("/recommend", "Aggregated"):
            r = rows[name]
            runs.append(
                {
                    "users": users,
                    "endpoint": name,
                    "requests_per_second": float(r["Requests/s"]),
                    "p50_ms": float(r["50%"]),
                    "p95_ms": float(r["95%"]),
                    "p99_ms": float(r["99%"]),
                    "failures": int(r["Failure Count"]),
                    "requests": int(r["Request Count"]),
                }
            )
    out.write_text(json.dumps(runs, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(runs, indent=1))
    if table is not None:
        info = json.loads(health.read_text(encoding="utf-8")) if health is not None and health.exists() else None
        table.write_text(markdown(runs, info), encoding="utf-8")


if __name__ == "__main__":
    extra = [Path(a) for a in sys.argv[3:5]]
    main(Path(sys.argv[1]), Path(sys.argv[2]), *extra)
