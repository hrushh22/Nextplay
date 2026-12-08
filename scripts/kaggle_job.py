"""Run a nextplay step as a private Kaggle job and fetch its small result files.

    python scripts/kaggle_job.py data --category Video_Games --wait

The repository is private and no credentials go to Kaggle, so the job carries the code itself: `src/` at the
current commit, packed into the job script. Dependency versions come from uv.lock. Large outputs (parquet tables)
stay on Kaggle, where later jobs read them; only JSON results are downloaded, into results/<category>/.

Needs the Kaggle CLI (`uv sync --group kaggle`) and KAGGLE_API_TOKEN. `--dry-run` writes the job without pushing.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

USER = "hmehta1199"
ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["polars", "orjson"]
RESULT_FILES = ["split.json", "data_checks.json", "data_card.json", "manifest.json"]
SCRATCH = Path("/Volumes/DevTools/scratch/nextplay")

TEMPLATE = """import base64, io, json, os, subprocess, sys, tarfile

COMMIT, PACKAGES, ARGS, BUNDLE = json.loads({payload!r})
print("nextplay code at", COMMIT, flush=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall("/tmp/nextplay", filter="data")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
env = dict(os.environ, PYTHONPATH="/tmp/nextplay/src", POLARS_MAX_THREADS="4")
subprocess.run([sys.executable, "-m", *ARGS], check=True, env=env)
"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def pinned(names: list[str]) -> list[str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {p["name"]: p["version"] for p in lock["package"]}
    return [f"{name}=={versions[name]}" for name in names]


def slug(category: str) -> str:
    return category.lower().replace("_", "-")


def write_job(folder: Path, name: str, args: list[str]) -> str:
    if git("status", "--porcelain", "src"):
        sys.exit("src/ has uncommitted changes: commit first, so the job's code matches a commit")
    commit = git("rev-parse", "HEAD")
    bundle = subprocess.run(
        ["git", "archive", "--format=tar.gz", commit, "src"], cwd=ROOT, check=True, capture_output=True
    )
    payload = json.dumps([commit, pinned(PACKAGES), args, base64.b64encode(bundle.stdout).decode()])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.py").write_text(TEMPLATE.format(payload=payload), encoding="utf-8")
    metadata = {
        "id": f"{USER}/{name}",
        "title": name,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return commit


def wait(name: str, poll: int = 60) -> str:
    while True:
        status = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{name}"], capture_output=True, text=True)
        line = (status.stdout + status.stderr).strip().splitlines()[-1]
        if any(s in line.upper() for s in ("COMPLETE", "ERROR", "CANCEL")):
            return line
        time.sleep(poll)


def fetch(name: str, dest: Path) -> None:
    """Download the job's outputs to scratch, keep the JSON results and the log, delete the rest."""
    tmp = SCRATCH / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    subprocess.run(
        ["kaggle", "kernels", "output", f"{USER}/{name}", "-p", str(tmp), "--file-pattern", r".*\.(json|log)$"],
        check=True,
        capture_output=True,
    )
    dest.mkdir(parents=True, exist_ok=True)
    for file in RESULT_FILES:
        if (tmp / file).exists():
            shutil.copy(tmp / file, dest / file)
    print(f"results in {dest.relative_to(ROOT)}; log and outputs in {tmp}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["data"])
    ap.add_argument("--category", required=True)
    ap.add_argument("--wait", action="store_true", help="wait for the job, then fetch its JSON results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    name = f"nextplay-{args.step}-{slug(args.category)}"
    module_args = ["nextplay.data.build", "--category", args.category, "--out", "/kaggle/working"]
    folder = ROOT / "runs/jobs" / name
    commit = write_job(folder, name, module_args)
    print(f"{name}: code at {commit[:7]}")
    if args.dry_run:
        return
    subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], check=True)
    if args.wait:
        print(wait(name))
        fetch(name, ROOT / "results" / slug(args.category).replace("-", "_"))


if __name__ == "__main__":
    main()
