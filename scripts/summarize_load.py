"""Turn locust's CSV files (one run per user count) into one table of throughput against latency.

python scripts/summarize_load.py results/serving results/serving/load.json
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def main(folder: Path, out: Path) -> None:
    runs = []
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


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
