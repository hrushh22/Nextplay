"""Run a nextplay step as a private Kaggle job and fetch its small result files.

    python scripts/kaggle_job.py data --category Video_Games --wait
    python scripts/kaggle_job.py baselines --category Video_Games --wait

The repository is private and no credentials go to Kaggle, so the job carries the code itself: `src/` at the
current commit, packed into the job script. Test and holdout steps also carry the committed validation settings
(results/<category>/**/summary_*.json and tuning_*.json) and evals/holdout.lock, so the job reads them from the
repo copy; the holdout steps refuse to run unless the lock matches (scripts/holdout_lock.py writes it).
Dependency versions come from uv.lock. Large outputs (parquet tables) stay on Kaggle, where later jobs read
them. Downloaded: JSON results and per-event ranks (no item ids, no review data; the ranker's test run also
returns llm_candidates.parquet, which holds per-user histories and is git-ignored), into results/<category>/.
Jobs run Python 3.12, like local development and CI.

Needs the Kaggle CLI (`uv sync --group kaggle`) and KAGGLE_API_TOKEN. `--dry-run` writes the job without pushing.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
from pathlib import Path
from typing import Any

USER = "hmehta1199"
ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["polars", "orjson", "numpy", "scipy"]
STEPS: dict[str, dict[str, Any]] = {
    "data": {"module": "nextplay.data.build", "packages": [], "needs": [], "folder": ""},
    "baselines": {"module": "nextplay.baselines", "packages": ["implicit"], "needs": ["data"], "folder": "val"},
    # uses the torch and transformers already on Kaggle's own Python; their versions are recorded in embed.json
    "embed": {"module": "nextplay.embed", "packages": [], "needs": ["data"], "folder": "embed", "system": True},
    "twotower": {
        "module": "nextplay.retrieval",
        "packages": ["faiss-cpu"],
        "needs": ["data", "embed", "baselines"],
        "folder": "twotower",
        "system": True,
    },
    "sasrec": {
        "module": "nextplay.sequential",
        "packages": [],
        "needs": ["data", "baselines"],
        "folder": "sasrec",
        "system": True,
        "gpu": True,
        "max_hours": 3,  # the weekly GPU quota is shared, so a stuck job must not drain it
    },
    # a second tuning round: it reads the first round's tuning record and writes into the same results folder
    "sasrec-wide": {
        "module": "nextplay.sequential",
        "packages": [],
        "needs": ["data", "baselines", "sasrec"],
        "folder": "sasrec",
        "system": True,
        "gpu": True,
        "max_hours": 3,
    },
    "sasrec-last": {  # round 3: reads round 2's tuning record, so it needs that job's output
        "module": "nextplay.sequential",
        "packages": [],
        "needs": ["data", "baselines", "sasrec-wide"],
        "folder": "sasrec",
        "system": True,
        "gpu": True,
        "max_hours": 3,
    },
    "tiger": {
        "module": "nextplay.generative",
        "packages": [],
        "needs": ["data", "embed", "baselines", "twotower"],
        "folder": "tiger",
        "system": True,
        "gpu": True,
        "max_hours": 3.5,
    },
    "ranker": {
        "module": "nextplay.ranking",
        "packages": [],
        "needs": ["data", "embed", "baselines", "twotower"],
        "folder": "ranker",
        "system": True,
    },
    # serving artifacts and the site's demo bundle from the validation-window weights (CPU); the test refits save
    # no two-tower weights and no calibrator. The bundle (demo/) is downloaded; the full artifacts stay on Kaggle.
    "export": {
        "module": "nextplay.serving.export",
        "packages": ["onnx", "onnxruntime"],
        "needs": ["data", "embed", "twotower", "ranker"],
        "folder": "export",
        "system": True,
    },
}
TEST_NEEDS = ["data", "embed", "baselines-test"]
STEPS |= {
    # test and holdout: refits with the settings frozen on validation; results go to results/<category>/<folder>
    "baselines-test": {
        "module": "nextplay.baselines",
        "packages": ["implicit"],
        "needs": ["data"],
        "folder": "test/baselines",
        "window": "test",
    },
    "twotower-test": {
        "module": "nextplay.retrieval",
        "packages": [],
        "needs": TEST_NEEDS,
        "folder": "test/twotower",
        "system": True,
        "window": "test",
    },
    "ranker-test": {
        "module": "nextplay.ranking",
        "packages": [],
        "needs": TEST_NEEDS,
        "folder": "test/ranker",
        "system": True,
        "window": "test",
    },
    "sasrec-test": {
        "module": "nextplay.sequential",
        "packages": [],
        "needs": ["data", "baselines-test"],
        "folder": "test/sasrec",
        "system": True,
        "gpu": True,
        "max_hours": 1.5,
        "window": "test",
    },
    "tiger-test": {
        "module": "nextplay.generative",
        "packages": [],
        "needs": [*TEST_NEEDS, "twotower-test"],
        "folder": "test/tiger",
        "system": True,
        "gpu": True,
        "max_hours": 2.5,
        "window": "test",
    },
    # multi-source candidates (validation): SASRec candidate lists on GPU, then everything else on CPU
    "multisource-sasrec": {
        "module": "nextplay.multisource",
        "args": ["--stage", "sasrec"],
        "packages": [],
        "needs": ["data", "sasrec-wide"],
        "folder": "multisource_sasrec",
        "system": True,
        "gpu": True,
        "max_hours": 1.5,
    },
    "multisource": {
        "module": "nextplay.multisource",
        "packages": [],
        "needs": ["data", "embed", "baselines", "twotower", "ranker", "sasrec-wide", "multisource-sasrec"],
        "folder": "multisource",
        "system": True,
    },
    # the analysis: verdicts, sensitivity, drift and staleness on test; the A/B replay on the holdout, once
    "analysis-test": {
        "module": "nextplay.analysis",
        "args": ["test"],
        "packages": [],
        "needs": ["data", "baselines-test", "twotower-test", "ranker-test", "sasrec-test", "tiger-test"],
        "folder": "test/analysis",
    },
    "analysis-holdout": {
        "module": "nextplay.analysis",
        "args": ["holdout"],
        "packages": [],
        "needs": ["data", "sasrec-test", "sasrec-holdout", "ranker-holdout"],
        "folder": "holdout/analysis",
        "window": "holdout",
    },
    # X2: an open LLM reorders the ranker's test candidates for 2,000 users
    "llm": {
        "module": "nextplay.llm_rerank",
        "packages": ["vllm"],
        "needs": ["data", "ranker-test"],
        "folder": "test/llm",
        "gpu": True,
        "max_hours": 3.0,
    },
    # X1 scale track (Electronics): embeddings and two-tower on GPU, ANN benchmark and ranker on CPU
    "scale-embed": {
        "module": "nextplay.scale",
        "args": ["embed"],
        "packages": [],
        "needs": ["data"],
        "folder": "scale",
        "system": True,
        "gpu": True,
        "max_hours": 1.5,
    },
    "scale-twotower": {
        "module": "nextplay.scale",
        "args": ["twotower", "--base", "--epochs", "5"],
        "packages": [],
        "needs": ["data", "scale-embed", "baselines"],
        "folder": "scale",
        "system": True,
        "gpu": True,
        "max_hours": 3.0,
    },
    "scale-ann": {
        "module": "nextplay.scale",
        "args": ["ann"],
        "packages": ["faiss-cpu"],
        "needs": ["scale-twotower"],
        "folder": "scale",
    },
    "scale-ranker": {
        "module": "nextplay.scale",
        "args": ["ranker"],
        "packages": [],
        "needs": ["data", "scale-embed", "baselines", "scale-twotower"],
        "folder": "scale",
        "system": True,
    },
    # the A/B replay arms, scored once after evals/holdout.lock is written
    "sasrec-holdout": {
        "module": "nextplay.sequential",
        "packages": [],
        "needs": ["data"],
        "folder": "holdout/sasrec",
        "system": True,
        "gpu": True,
        "max_hours": 0.8,
        "window": "holdout",
    },
    "ranker-holdout": {
        "module": "nextplay.ranking",
        "packages": [],
        "needs": ["data", "embed"],
        "folder": "holdout/ranker",
        "system": True,
        "window": "holdout",
    },
}
SCRATCH = Path("/Volumes/DevTools/scratch/nextplay")

TEMPLATE = """import base64, io, json, os, subprocess, sys, tarfile

COMMIT, PACKAGES, ARGS, BUNDLE, SYSTEM = json.loads({payload!r})
print("nextplay code at", COMMIT, flush=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall("/tmp/nextplay", filter="data")
def sh(*cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


if SYSTEM:
    python = sys.executable
    sh(python, "-m", "pip", "install", "-q", *PACKAGES)
else:
    python = "/tmp/py312/bin/python"
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    sh(sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", "/tmp/py312")
    sh(sys.executable, "-m", "uv", "pip", "install", "-q", "--python", python, *PACKAGES)
env = dict(os.environ, PYTHONPATH="/tmp/nextplay/src", NEXTPLAY_COMMIT=COMMIT, OPENBLAS_NUM_THREADS="1")
sh(python, "-u", "-m", *ARGS, env=env)
"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def pinned(names: list[str]) -> list[str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {p["name"]: p["version"] for p in lock["package"]}
    return [f"{name}=={versions[name]}" for name in names]


def slug(category: str) -> str:
    return category.lower().replace("_", "-")


def settings_files(category_dir: str) -> list[str]:
    """Committed summary and tuning files of a category (paths from the repository root), and the holdout lock if it
    exists. They must be committed and unchanged, so the job reads what the history records."""
    found = git("ls-files", f"results/{category_dir}", "evals/holdout.lock").splitlines()
    files = [f for f in found if Path(f).name.startswith(("summary_", "tuning_")) and f.endswith(".json")]
    files += [f for f in found if f.endswith("holdout.lock") or f == f"results/{category_dir}/split.json"]
    if git("status", "--porcelain", "--", *files):
        sys.exit("a settings file has uncommitted changes: commit first")
    return files


def pack(commit: str, files: list[str]) -> bytes:
    """`src/` at the commit, plus the working-tree copies of `files` (checked clean), as one tar.gz."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit, "src", "scripts/export_demo.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(archive)) as source, tarfile.open(fileobj=out, mode="w:gz") as target:
        for member in source:
            target.addfile(member, source.extractfile(member) if member.isfile() else None)
        for name in files:
            target.add(ROOT / name, arcname=name)
    return out.getvalue()


def write_job(
    folder: Path,
    name: str,
    args: list[str],
    packages: list[str],
    sources: list[str],
    system: bool = False,
    gpu: bool = False,
    results: str | None = None,
) -> str:
    """`results` (a category folder name) adds that category's committed settings files and the holdout lock."""
    if git("status", "--porcelain", "src"):
        sys.exit("src/ has uncommitted changes: commit first, so the job's code matches a commit")
    commit = git("rev-parse", "HEAD")
    bundle = pack(commit, settings_files(results) if results else [])
    # on Kaggle's own Python only the small libraries are installed, so its numpy and torch stay consistent
    names = ["polars", "orjson", *packages] if system else PACKAGES + packages
    payload = json.dumps([commit, pinned(names), args, base64.b64encode(bundle).decode(), system])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.py").write_text(TEMPLATE.format(payload=payload), encoding="utf-8")
    metadata = {
        "id": f"{USER}/{name}",
        "title": name,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [f"{USER}/{source}" for source in sources],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return commit


def status(name: str) -> str:
    result = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{name}"], capture_output=True, text=True)
    return (result.stdout + result.stderr).strip().splitlines()[-1]


def download(name: str) -> Path:
    """Download JSON results, rank files and the log (never the data tables) to scratch."""
    tmp = SCRATCH / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    subprocess.run(
        [
            "kaggle",
            "kernels",
            "output",
            f"{USER}/{name}",
            "-p",
            str(tmp),
            "--file-pattern",
            r"(.*\.(json|log)|ranks_.*\.parquet|llm_candidates\.parquet|demo/.*)$",
        ],
        check=True,
        capture_output=True,
    )
    return tmp


def wait(name: str, commit: str, poll: int = 60) -> tuple[str, Path]:
    """Wait for the run of `commit` to end. Right after a push the status can still describe the previous run, so
    a finished status only counts once the downloaded log names this commit."""
    while True:
        line = status(name)
        if any(s in line.upper() for s in ("COMPLETE", "ERROR", "CANCEL")):
            tmp = download(name)
            if any(f"code at {commit}" in log.read_text(errors="replace") for log in tmp.glob("*.log")):
                return line, tmp
        time.sleep(poll)


def fetch(tmp: Path, dest: Path) -> None:
    """Keep the result files from a downloaded run."""
    dest.mkdir(parents=True, exist_ok=True)
    for file in sorted([*tmp.glob("*.json"), *tmp.glob("ranks_*.parquet"), *tmp.glob("llm_candidates.parquet")]):
        shutil.copy(file, dest / file.name)
    print(f"results in {dest.relative_to(ROOT)}; log in {tmp}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("--category", required=True)
    ap.add_argument("--wait", action="store_true", help="wait for the job, then fetch its JSON results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    step = STEPS[args.step]
    name = f"nextplay-{args.step}-{slug(args.category)}"
    module_args = [step["module"], "--out", "/kaggle/working", *step.get("args", [])]
    if args.step == "data":
        module_args += ["--category", args.category]
    category_dir = slug(args.category).replace("-", "_")
    if "window" in step:  # the packed results land in /tmp/nextplay/results, next to src
        module_args += ["--window", step["window"], "--frozen", f"/tmp/nextplay/results/{category_dir}"]
    folder = ROOT / "runs/jobs" / name
    sources = [f"nextplay-{need}-{slug(args.category)}" for need in step["needs"]]
    commit = write_job(
        folder,
        name,
        module_args,
        step["packages"],
        sources,
        step.get("system", False),
        step.get("gpu", False),
        category_dir if "window" in step else None,
    )
    print(f"{name}: code at {commit[:7]}")
    if args.dry_run:
        return
    push = ["kaggle", "kernels", "push", "-p", str(folder)]
    if step.get("gpu"):  # the default can be a P100, which current torch builds no longer support
        push += ["--accelerator", "NvidiaTeslaT4", "--timeout", str(int(step["max_hours"] * 3600))]
    subprocess.run(push, check=True)
    if args.wait:
        line, tmp = wait(name, commit)
        print(line)
        if "COMPLETE" not in line.upper():
            sys.exit(f"{name} did not complete; log in {tmp}")
        fetch(tmp, ROOT / "results" / category_dir / step["folder"])


if __name__ == "__main__":
    main()
