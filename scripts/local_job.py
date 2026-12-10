"""Run a GPU step on this Mac's Apple GPU (MPS) instead of Kaggle, when the Mac is free.

    python scripts/local_job.py tiger --category Video_Games -- --tuning-hours 99
    python scripts/local_job.py sasrec-test --category Video_Games

Same contract as scripts/launch.py: a detached worktree of HEAD (on the drive), so the code that runs is a commit
and the frozen validation settings are the committed ones; results (JSON and rank files) are copied back into
results/<category>/<folder>. Inputs: the data tables and item text vectors downloaded once from the Kaggle data
and embed jobs (scratch, never committed), and copies of the committed rank files of the steps the Kaggle job
would mount. Only steps whose inputs are those can run here. The run records the device ("mps") and the host in
local_run.json, so results say where they ran.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from launch import ROOT, SCRATCH, git, kaggle_job  # noqa: E402

LOCAL = SCRATCH / "local"
STEPS = (
    "tiger",
    "sasrec-test",
    "tiger-test",
    "sasrec-holdout",
    # X1 (Electronics): the four steps share one work folder, so each reads the previous step's vectors and weights
    "scale-embed",
    "scale-twotower",
    "scale-ann",
    "scale-ranker",
)
NO_RANKS = ("data", "embed")


def scale_flags(sub: str, data: Path, work: Path, baselines: Path) -> list[str]:
    """The inputs of a nextplay.scale subcommand, all local: data tables, the shared work folder, baseline ranks."""
    text = ["--text", str(work / "item_text.npy")]
    return {
        "embed": ["--data", str(data)],
        "twotower": ["--data", str(data), *text, "--baselines", str(baselines)],
        "ann": ["--vectors", str(work)],
        "ranker": ["--data", str(data), *text, "--baselines", str(baselines), "--retrieval", str(work)],
    }[sub]


def host() -> str:
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    return f"{chip.strip() or platform.machine()}, macOS {platform.mac_ver()[0]}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("--category", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("extra", nargs="*", help="after --: more arguments for the step's module")
    args = ap.parse_args()

    job = kaggle_job()
    step = job.STEPS[args.step]
    name = job.slug(args.category)
    category = name.replace("-", "_")
    data = LOCAL / "inputs" / f"data-{name}" / "data"
    text = LOCAL / "inputs" / f"embed-{name}" / "item_text.npy"
    scale = args.step.startswith("scale-")
    for needed in (data / "events.parquet", *([] if scale else [text])):
        if not needed.exists():
            sys.exit(f"missing {needed}: download it from the Kaggle data/embed job output first")

    commit = git("rev-parse", "HEAD")
    tag = f"{args.step}-{name}-{commit[:7]}"
    tree = LOCAL / "trees" / f"{tag}-{int(time.time())}"
    out = LOCAL / "out" / (f"scale-{name}" if scale else tag)  # the scale steps keep one work folder
    others = LOCAL / "others" / tag
    for folder in (others,) if scale else (out, others):
        shutil.rmtree(folder, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    others.mkdir(parents=True)
    tree.parent.mkdir(parents=True, exist_ok=True)
    git("worktree", "add", "--detach", str(tree), commit)
    started = datetime.now().astimezone()
    print(f"{started.isoformat()}: {args.step} ({args.category}) at {commit[:7]} on {args.device}", flush=True)
    try:
        # copies of the committed rank files of the steps the Kaggle job would mount, one folder per step
        for need in step["needs"]:
            if need not in NO_RANKS and not need.startswith("scale-"):
                shutil.copytree(tree / "results" / category / job.STEPS[need]["folder"], others / need)
        cmd = [sys.executable, "-m", step["module"], "--out", str(out)]  # not niced: macOS slows background work a lot
        if scale:
            sub = step["args"][0]
            cmd += [*step["args"], *scale_flags(sub, data, out, others / "baselines")]
        else:
            cmd += ["--data", str(data)]
            if step["module"] == "nextplay.generative":
                cmd += ["--text", str(text)]
            cmd += ["--others", str(others), *step.get("args", [])]
        if step.get("window"):
            cmd += ["--window", step["window"], "--frozen", str(tree / "results" / category)]
        cmd += args.extra
        env = os.environ | {
            "PYTHONPATH": str(tree / "src"),
            "NEXTPLAY_COMMIT": commit,
            "NEXTPLAY_DEVICE": args.device,
            "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        }
        with (LOCAL / f"{tag}.log").open("w") as log:
            code = subprocess.run(cmd, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        git("worktree", "remove", "--force", str(tree))
    hours = (datetime.now().astimezone() - started).total_seconds() / 3600
    if code == 0:
        dest = ROOT / "results" / category / step["folder"]
        dest.mkdir(parents=True, exist_ok=True)
        for file in sorted([*out.glob("*.json"), *out.glob("ranks_*.parquet")]):
            shutil.copy(file, dest / file.name)
        record = {
            "step": args.step,
            "code_commit": commit,
            "device": args.device,
            "host": host(),
            "started": started.isoformat(),
            "hours": round(hours, 2),
            "extra_args": args.extra,
        }
        record_name = f"local_run_{args.step}.json" if scale else "local_run.json"  # the scale steps share a folder
        (dest / record_name).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(f"results copied to {dest.relative_to(ROOT)}")
    print(f"{args.step}: exit {code} after {hours:.2f} h; log {LOCAL / f'{tag}.log'}", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
