"""Build one category's processed tables, split, checks and data card.

    python -m nextplay.data.build --category Video_Games --out /kaggle/working

Writes data/{events,items,users}.parquet plus split.json, data_checks.json, data_card.json and manifest.json.
Exits with status 1 if any leakage check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from nextplay.data import source
from nextplay.data.card import build_card
from nextplay.data.checks import run_checks
from nextplay.data.parse import parse_meta, parse_reviews
from nextplay.data.split import (
    Rule,
    add_availability,
    annotate,
    assign_windows,
    choose_windows,
    mark_core,
    monthly_counts,
    prepare,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def run(category: str, reviews: str | Path, meta: str | Path, out: Path, rule: Rule) -> bool:
    started = time.time()
    raw_reviews = parse_reviews(source.lines(reviews))
    print(f"reviews: {raw_reviews.height:,} rows in {time.time() - started:.0f}s", flush=True)
    raw_meta, detail_keys = parse_meta(source.lines(meta))
    print(f"meta: {raw_meta.height:,} items in {time.time() - started:.0f}s", flush=True)

    events, items, users, counts = prepare(raw_reviews, raw_meta)
    del raw_reviews, raw_meta
    events = annotate(events)
    split, tried = choose_windows(events, rule)
    monthly = monthly_counts(events)
    counts["events_before_end_filter"] = events.height
    events = mark_core(assign_windows(events, split), rule.k_core)
    items = add_availability(items, events)

    checks = run_checks(events, items, split, rule)
    src = {"repo": source.REPO, "revision": source.REVISION, "category": category}
    card = build_card(src, counts, events, items, split, tried, rule, detail_keys, monthly)

    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    tables = {"events": events, "items": items, "users": users}
    for name, table in tables.items():
        table.write_parquet(data / f"{name}.parquet", compression="zstd", statistics=True)
    manifest = {name: {"rows": t.height, "sha256": _sha256(data / f"{name}.parquet")} for name, t in tables.items()}
    _write_json(out / "split.json", split.to_json())
    _write_json(out / "data_checks.json", checks)
    _write_json(out / "data_card.json", card)
    _write_json(
        out / "manifest.json", {"source": src, "code_commit": os.environ.get("NEXTPLAY_COMMIT", "local")} | manifest
    )

    failed = [name for name, result in checks.items() if not result["passed"]]
    print(f"split: {split.to_json()}", flush=True)
    print(f"checks failed: {failed or 'none'}; total {time.time() - started:.0f}s", flush=True)
    return not failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reviews", help="local file instead of the pinned source")
    ap.add_argument("--meta", help="local file instead of the pinned source")
    args = ap.parse_args()
    reviews = args.reviews or source.url(args.category, "reviews")
    meta = args.meta or source.url(args.category, "meta")
    sys.exit(0 if run(args.category, reviews, meta, args.out, Rule()) else 1)


if __name__ == "__main__":
    main()
