"""Launch one Kaggle step from a clean checkout of the current commit, and keep GPU steps inside an hour budget.

    python scripts/launch.py ranker-test --category Video_Games
    python scripts/launch.py tiger --category Video_Games --not-before 2026-12-11T16:05-08:00

Work in progress may sit in the working tree, so each launch gets its own detached worktree of HEAD (on the
drive), runs scripts/kaggle_job.py --wait there, and copies the fetched results back into this repository.

The account's weekly GPU quota is shared with another project, so nextplay keeps one GPU lane and an hour
budget: before a GPU push, the hours already used plus the step's time limit must fit; the step's --timeout is
that limit, so it can never run past it. Hours go to a ledger outside the repo (wall time from push to finish, an
upper bound on what Kaggle counts).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/Volumes/DevTools/scratch/nextplay")
LEDGER = SCRATCH / "gpu_ledger.json"
WEEK_START = "2026-12-11T16:00-08:00"


def kaggle_job() -> Any:
    spec = importlib.util.spec_from_file_location("kaggle_job", ROOT / "scripts/kaggle_job.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def read(ledger: Path) -> list[dict[str, Any]]:
    return json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else []


def used(entries: list[dict[str, Any]], week_start: datetime) -> float:
    return float(sum(e["hours"] for e in entries if datetime.fromisoformat(e["pushed_at"]) >= week_start))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--category", required=True)
    ap.add_argument("--not-before", type=datetime.fromisoformat, help="ISO time with offset")
    ap.add_argument("--budget-hours", type=float, default=10.0, help="GPU hours nextplay may use this week")
    ap.add_argument("--week-start", type=datetime.fromisoformat, default=datetime.fromisoformat(WEEK_START))
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    args = ap.parse_args()

    job = kaggle_job()
    step = job.STEPS[args.step]
    gpu = bool(step.get("gpu"))
    if args.not_before:
        while (wait := (args.not_before - datetime.now(args.not_before.tzinfo)).total_seconds()) > 0:
            print(f"waiting {timedelta(seconds=int(wait))} until {args.not_before.isoformat()}", flush=True)
            time.sleep(min(wait, 1800))
    entries = read(args.ledger)
    spent = used(entries, args.week_start)
    if gpu and spent + step["max_hours"] > args.budget_hours:
        sys.exit(f"budget: {spent:.2f} h used, {args.step} may take {step['max_hours']} h, cap {args.budget_hours} h")

    commit = git("rev-parse", "HEAD")
    tree = SCRATCH / "launch" / f"{args.step}-{args.category.lower()}-{commit[:7]}-{int(time.time())}"
    tree.parent.mkdir(parents=True, exist_ok=True)
    git("worktree", "add", "--detach", str(tree), commit)
    pushed = datetime.now().astimezone()
    print(f"{pushed.isoformat()}: {args.step} ({args.category}) at {commit[:7]}; GPU used before: {spent:.2f} h")
    try:
        cmd = [sys.executable, "scripts/kaggle_job.py", args.step, "--category", args.category, "--wait"]
        code = subprocess.run(cmd, cwd=tree).returncode
        category = job.slug(args.category).replace("-", "_")
        fetched = tree / "results" / category / step["folder"]
        if code == 0 and fetched.exists():
            dest = ROOT / "results" / category / step["folder"]
            shutil.copytree(fetched, dest, dirs_exist_ok=True)
            print(f"results copied to {dest.relative_to(ROOT)}")
    finally:
        git("worktree", "remove", "--force", str(tree))
    hours = (datetime.now().astimezone() - pushed).total_seconds() / 3600
    if gpu:
        entry = {
            "step": args.step,
            "category": args.category,
            "pushed_at": pushed.isoformat(),
            "hours": round(hours, 3),
        }
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        args.ledger.write_text(json.dumps([*read(args.ledger), entry | {"exit": code}], indent=1) + "\n", "utf-8")
        print(f"GPU used: {spent + hours:.2f} of {args.budget_hours} h")
    print(f"{args.step}: exit {code} after {hours:.2f} h", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
