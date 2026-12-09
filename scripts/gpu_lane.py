"""Run one Kaggle GPU step inside nextplay's share of the account's GPU quota.

    python scripts/gpu_lane.py tiger --category Video_Games --not-before 2026-12-11T16:05-08:00

The weekly quota is shared with another project, so nextplay keeps to one lane and an hour budget. Before a push,
the hours already used plus this step's time limit must fit in the budget; the step's --timeout is that limit, so
it can never run past it. Hours are recorded in a ledger outside the repo (wall time from push to finish, an upper
bound on what Kaggle counts).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path("/Volumes/DevTools/scratch/nextplay/gpu_ledger.json")


def steps() -> dict[str, dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("kaggle_job", ROOT / "scripts/kaggle_job.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.STEPS)


def read(ledger: Path) -> list[dict[str, Any]]:
    return json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else []


def used(entries: list[dict[str, Any]], week_start: datetime) -> float:
    return sum(e["hours"] for e in entries if datetime.fromisoformat(e["pushed_at"]) >= week_start)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--category", required=True)
    ap.add_argument("--not-before", type=datetime.fromisoformat, help="ISO time with offset")
    ap.add_argument("--budget-hours", type=float, default=10.0)
    ap.add_argument(
        "--week-start", type=datetime.fromisoformat, default=datetime.fromisoformat("2026-12-11T16:00-08:00")
    )
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    args = ap.parse_args()

    step = steps()[args.step]
    if not step.get("gpu"):
        sys.exit(f"{args.step} is not a GPU step; run it with scripts/kaggle_job.py")
    if args.not_before:
        while (wait := (args.not_before - datetime.now(args.not_before.tzinfo)).total_seconds()) > 0:
            print(f"waiting {timedelta(seconds=int(wait))} until {args.not_before.isoformat()}", flush=True)
            time.sleep(min(wait, 1800))
    entries = read(args.ledger)
    spent = used(entries, args.week_start)
    if spent + step["max_hours"] > args.budget_hours:
        sys.exit(f"budget: {spent:.2f} h used, {args.step} may take {step['max_hours']} h, cap {args.budget_hours} h")
    pushed = datetime.now().astimezone()
    print(f"{pushed.isoformat()}: {args.step} ({args.category}), {spent:.2f} h used before it", flush=True)
    cmd = [sys.executable, str(ROOT / "scripts/kaggle_job.py"), args.step, "--category", args.category, "--wait"]
    code = subprocess.run(cmd, cwd=ROOT).returncode
    hours = (datetime.now().astimezone() - pushed).total_seconds() / 3600
    entry = {"step": args.step, "category": args.category, "pushed_at": pushed.isoformat(), "hours": round(hours, 3)}
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    args.ledger.write_text(json.dumps([*entries, entry | {"exit": code}], indent=1) + "\n", encoding="utf-8")
    print(
        f"{args.step}: exit {code} after {hours:.2f} h; {spent + hours:.2f} of {args.budget_hours} h used", flush=True
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
