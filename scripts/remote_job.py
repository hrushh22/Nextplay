"""Run GPU steps of nextplay on free remote GPUs (Modal or Lightning AI) instead of Kaggle's shared quota.

    python scripts/remote_job.py modal llm
    python scripts/remote_job.py lightning scale-embed scale-twotower scale-ann scale-ranker
    python scripts/remote_job.py modal scale-embed scale-twotower scale-ann scale-ranker --dry-run

Same contract as scripts/kaggle_job.py: the code that runs is `src/` at HEAD (a commit; src must be clean), the steps
come from kaggle_job.STEPS (module, arguments, results folder), and only small result files (*.json,
ranks_*.parquet) are copied back into results/<category>/<folder>, next to a remote_run.json that records the
provider, GPU type and count, commit, start time, hours and arguments. Large intermediates (item vectors, model
weights) stay in the provider's storage between the chained scale steps. Inputs (data tables, baseline ranks, the
LLM candidates, which hold user histories) are uploaded once to the user's private storage: they are never committed.

Run it with the client environment, not the project's:
    /Volumes/DevTools/venvs/remote-gpu/bin/python scripts/remote_job.py ...
Modal credentials are read from secrets/modal.env (git-ignored) into this process's environment only; they are never
printed or sent to the other provider. Lightning uses its own login (see below), not keys. Every remote call has a
timeout.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/Volumes/DevTools/scratch/nextplay")
INPUTS = SCRATCH / "local" / "inputs"
RESULT_FILE = re.compile(r".*\.json$|ranks_.*\.parquet$")
VLLM = "vllm==0.10.2"  # not in uv.lock (the Kaggle job leaves it unpinned); recorded versions are in remote_run.json
PINNED = ["polars", "orjson", "numpy", "scipy"]
RECORD = ["torch", "transformers", "vllm", "numpy", "polars", "faiss-cpu", "scipy"]
# USD per hour, public list prices as an assumption (the provider's dashboard is the quote)
PRICES = {"L4": 0.80, "T4": 0.59, "CPU": 0.40}
GPUS = {"modal": {"L4": "L4", "T4": "T4"}}  # provider -> machine name for a GPU type

SCALE_IN = {
    "data-electronics/split.json": INPUTS / "data-electronics/split.json",
    "data-electronics/data/events.parquet": INPUTS / "data-electronics/data/events.parquet",
    "data-electronics/data/items.parquet": INPUTS / "data-electronics/data/items.parquet",
}
for _p in sorted((INPUTS / "baselines-electronics").glob("ranks_*.parquet")):
    SCALE_IN[f"baselines-electronics/{_p.name}"] = _p
# Per step: category, files to upload (remote path under the inputs root -> local file), the GPU the step wants, the
# time limit in hours, extra module arguments (paths are filled in by module_args), and its image.
STEPS: dict[str, dict[str, Any]] = {
    "llm": {
        "category": "Video_Games",
        "inputs": {
            "data-video-games/split.json": INPUTS / "data-video-games/split.json",
            "data-video-games/data/events.parquet": INPUTS / "data-video-games/data/events.parquet",
            "data-video-games/data/items.parquet": INPUTS / "data-video-games/data/items.parquet",
            "llm_candidates.parquet": ROOT / "results/video_games/test/ranker/llm_candidates.parquet",
        },
        "gpu": "L4",
        "gpus": 2,  # llm_rerank runs one vLLM engine per GPU, on a shard of the requests
        "hours": 4.0,
        "image": "llm",
    },
    "scale-embed": {
        "category": "Electronics",
        "inputs": SCALE_IN,
        "gpu": "L4",
        "gpus": 1,
        "hours": 4.0,
        "image": "scale",
    },
    "scale-twotower": {
        "category": "Electronics",
        "inputs": SCALE_IN,
        "gpu": "L4",
        "gpus": 1,
        "hours": 4.0,
        "image": "scale",
    },
    "scale-ann": {
        "category": "Electronics",
        "inputs": SCALE_IN,
        "gpu": None,
        "gpus": 0,
        "hours": 4.0,
        "image": "scale",
    },
    "scale-ranker": {
        "category": "Electronics",
        "inputs": SCALE_IN,
        "gpu": None,
        "gpus": 0,
        "hours": 4.0,
        "image": "scale",
    },
}
IMAGES = {  # pip packages (without torch for the LLM image, which takes the one vLLM pins)
    "llm": [VLLM, "huggingface_hub", "polars", "orjson", "scipy"],
    "scale": ["torch", "transformers", "faiss-cpu", *PINNED],
}


def load_kaggle_job() -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("kaggle_job", ROOT / "scripts/kaggle_job.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


# ---- pure parts (unit-tested) ------------------------------------------------------------------------------------


def module_args(step: str, kaggle_step: dict[str, Any], base: str, out: str, gpus: int | None = None) -> list[str]:
    """`python -m` arguments for a step, with this provider's folder layout instead of /kaggle/input."""
    spec = STEPS[step]
    given = list(kaggle_step.get("args", []))
    args = [kaggle_step["module"], "--out", out, *given]
    data = f"{base}/data-electronics/data"
    if step == "llm":
        args += [
            "--data", f"{base}/data-video-games/data",
            "--candidates", f"{base}/llm_candidates.parquet",
            "--gpus", str(gpus or spec["gpus"]),
        ]  # fmt: skip
    elif step == "scale-embed":
        args += ["--data", data]
    elif step in ("scale-twotower", "scale-ranker"):
        args += ["--data", data, "--text", f"{out}/item_text.npy", "--baselines", f"{base}/baselines-electronics"]
        if step == "scale-ranker":
            args += ["--retrieval", out]
    elif step == "scale-ann":
        args += ["--vectors", out]
    return args


def results_dir(step: str, kaggle_step: dict[str, Any]) -> Path:
    return ROOT / "results" / STEPS[step]["category"].lower() / kaggle_step["folder"]


def select_results(names: list[str]) -> list[str]:
    """Result files worth copying back: JSON summaries and per-event rank files. Never the vectors or weights."""
    return sorted(n for n in names if RESULT_FILE.fullmatch(Path(n).name))


def pack_code(commit: str) -> bytes:
    """`src/` at the commit as a tar.gz: the job runs a commit, whatever the working tree holds."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit, "src"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(archive)) as source, tarfile.open(fileobj=out, mode="w:gz") as target:
        for member in source:
            target.addfile(member, source.extractfile(member) if member.isfile() else None)
    return out.getvalue()


def pins(names: list[str]) -> list[str]:
    """uv.lock versions for packages the lock knows (torch without the lock's "+cpu" tag: the jobs take the CUDA
    wheel of the same release); others (vllm, transformers, huggingface_hub) stay as given."""
    import tomllib

    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {p["name"]: p["version"].split("+")[0] for p in lock["package"]}
    return [f"{n}=={versions[n]}" if n in versions and "==" not in n else n for n in names]


def estimate_usd(gpu: str | None, count: int, hours: float) -> float:
    return round(hours * (PRICES[gpu] * count if gpu else PRICES["CPU"]), 2)


def run_record(step: str, provider: str, commit: str, started: datetime, hours: float, args: list[str],
               gpu: str | None, count: int, versions: dict[str, str]) -> dict[str, Any]:  # fmt: skip
    return {
        "step": step,
        "gpu": gpu or "none (CPU)",
        "gpu_count": count,
        "started": started.isoformat(),
        "hours": round(hours, 2),
        "args": args,
        "versions": versions,
        "estimated_usd": estimate_usd(gpu, count, hours),
        "provider": provider,
        "code_commit": commit,
    }


def write_run_file(dest: Path, provider: str, commit: str, record: dict[str, Any]) -> None:
    """remote_run.json holds one entry per step that ran into this folder (a later run of a step replaces it)."""
    path = dest / "remote_run.json"
    steps: list[dict[str, Any]] = []
    if path.exists():
        steps = [s for s in json.loads(path.read_text(encoding="utf-8"))["steps"] if s["step"] != record["step"]]
    steps.append(record)
    dest.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"provider": provider, "code_commit": commit, "steps": steps}, indent=1) + "\n", "utf-8")


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=value lines of a credentials file (comments and blanks skipped; quotes stripped)."""
    found: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            found[key.removeprefix("export ").strip()] = value.strip().strip("'\"")
    return found


# ---- the part that runs on the remote machine (standard library only) ---------------------------------------------


def execute(
    bundle: bytes, args: list[str], commit: str, out: str, hours: float, log: str, python: str | None = None
) -> dict[str, Any]:
    """Unpack the code, run `python -m <args>` with a time limit and report. Runs on the remote machine."""
    import tempfile

    code = Path(tempfile.mkdtemp(prefix="nextplay-"))
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tar:
        tar.extractall(code, filter="data")
    Path(out).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(code / "src"), NEXTPLAY_COMMIT=commit, OPENBLAS_NUM_THREADS="1")
    started = time.time()
    print(f"nextplay code at {commit}", flush=True)
    with open(log, "w") as handle:
        try:
            proc = subprocess.run(
                [python or sys.executable, "-u", "-m", *args], env=env, stdout=handle, stderr=subprocess.STDOUT,
                timeout=hours * 3600,
            )  # fmt: skip
            code_ = proc.returncode
        except subprocess.TimeoutExpired:
            code_ = -9
    text = Path(log).read_text(errors="replace")
    versions = {}
    for name in RECORD:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[name] = importlib.metadata.version(name)
    names = [str(p.relative_to(out)) for p in Path(out).rglob("*") if p.is_file()]
    return {
        "exit": code_,
        "seconds": time.time() - started,
        "log_tail": text[-6000:],
        "versions": versions,
        "files": select_results(names),
        "all_files": names,
    }


# ---- Modal -------------------------------------------------------------------------------------------------------


def modal_step(kaggle: Any, step: str, bundle: bytes, commit: str, dry: bool) -> dict[str, Any]:
    import modal

    spec = STEPS[step]
    ks = kaggle.STEPS[step]
    gpu_count = spec["gpus"]
    gpu = f"{GPUS['modal'][spec['gpu']]}:{gpu_count}" if spec["gpu"] else None
    args = module_args(step, ks, "/inputs", "/work/" + ("llm" if step == "llm" else "scale"))
    app = modal.App(f"nextplay-{step}")
    inputs = modal.Volume.from_name("nextplay-inputs", create_if_missing=True)
    work = modal.Volume.from_name("nextplay-work", create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12").pip_install(*pins(IMAGES[spec["image"]]))
    if dry:
        return {"args": args, "gpu": gpu, "image": IMAGES[spec["image"]]}
    # upload inputs once (skipped when a file of the same size is already there)
    present = {e.path: e.size for e in inputs.listdir("/", recursive=True)}
    with inputs.batch_upload(force=True) as batch:
        for remote, local in spec["inputs"].items():
            if present.get(remote) != Path(local).stat().st_size:
                print(f"uploading {remote}", flush=True)
                batch.put_file(str(local), remote)
    hours = spec["hours"]

    @app.function(
        image=image, gpu=gpu, timeout=int(hours * 3600) + 600, volumes={"/inputs": inputs, "/work": work},
        cpu=None if gpu else 8, memory=65536, serialized=True,
    )  # fmt: skip
    def remote(bundle: bytes, args: list[str], commit: str, hours: float) -> dict[str, Any]:
        result = execute(bundle, args, commit, args[args.index("--out") + 1], hours, "/tmp/job.log")
        out = args[args.index("--out") + 1]
        result["blobs"] = {n: Path(out, n).read_bytes() for n in result["files"]}
        work.commit()
        return result

    started = datetime.now().astimezone()
    with modal.enable_output(), app.run():
        result = remote.remote(bundle, args, commit, hours)
    result.update(started=started, args=args, gpu=spec["gpu"], gpu_count=gpu_count)
    return result


# ---- Lightning ---------------------------------------------------------------------------------------------------
# Lightning refuses remote commands and uploads into Studios (API lockdown), so nothing runs from here: this side
# copies the code bundle, the inputs and the step list to the teamspace Drive (`lightning cp`), starts the Studio, and
# scripts/lightning_chain.sh (installed once from the Studio's own terminal) runs the steps there. The keeper
# (scripts/lightning_keeper.py) restarts the Studio after each 4-hour session and downloads the small results, which
# import_lightning() turns into the same results folder and remote_run.json as the other providers.
# The CLI and SDK only ever run with HOME set to their own folder, so this project's login is separate from others.

LIGHTNING_HOME = Path("/Volumes/DevTools/nextplay-lightning-home")
LIGHTNING_BIN = "/Volumes/DevTools/venvs/lightning/bin/lightning"
STEP_HOURS = {
    "scale-embed": (1.6, 1.5),
    "scale-twotower": (3.0, 3.0),
    "scale-ann": (0.3, 0.5),
    "scale-ranker": (1.5, 2.5),
}
STAGE = SCRATCH / "lightning-stage"
STUDIO_NAME = "nextplay"


def lightning_env() -> dict[str, str]:
    return dict(os.environ, HOME=str(LIGHTNING_HOME))


def steps_file(kaggle: Any, steps: list[str]) -> str:
    """steps.txt for the chain: name, hours the step needs, hours it may run, arguments with @IN@ and @OUT@."""
    lines = []
    for step in steps:
        need, most = STEP_HOURS[step]
        args = module_args(step, kaggle.STEPS[step], "@IN@", "@OUT@")
        lines.append("\t".join([step, str(need), str(most), " ".join(args)]))
    return "\n".join(lines) + "\n"


def cp(source: str, target: str, recursive: bool = False) -> None:
    cmd = [LIGHTNING_BIN, "cp", *(["-r"] if recursive else []), source, target]
    subprocess.run(cmd, env=lightning_env(), check=True, capture_output=True, timeout=7200)


def lightning_prepare(kaggle: Any, steps: list[str], bundle: bytes, commit: str, org: str, teamspace: str) -> None:
    """Copy code, inputs and the chain script to the teamspace Drive; create and start the Studio on a T4."""
    drive = f"lit://{org}/{teamspace}/uploads/nextplay"
    if STAGE.exists():
        subprocess.run(["rm", "-rf", str(STAGE)], check=True)
    STAGE.mkdir(parents=True)
    (STAGE / "code.tar.gz").write_bytes(bundle)
    (STAGE / "commit.txt").write_text(commit, encoding="utf-8")
    (STAGE / "steps.txt").write_text(steps_file(kaggle, steps), encoding="utf-8")
    (STAGE / "requirements.txt").write_text(" ".join(f"'{p}'" for p in pins(IMAGES["scale"])), encoding="utf-8")
    (STAGE / "lightning_chain.sh").write_bytes((ROOT / "scripts/lightning_chain.sh").read_bytes())
    for name in ("code.tar.gz", "commit.txt", "steps.txt", "requirements.txt", "lightning_chain.sh"):
        cp(str(STAGE / name), f"{drive}/{name}")
    for remote, local in {r: f for s in steps for r, f in STEPS[s]["inputs"].items()}.items():
        print(f"uploading {remote}", flush=True)
        cp(str(local), f"{drive}/inputs/{remote}")
    os.environ["HOME"] = str(LIGHTNING_HOME)  # the SDK reads the login from here
    from lightning_sdk import Machine, Studio  # type: ignore[import-not-found,unused-ignore]

    studio = Studio(name=STUDIO_NAME, teamspace=teamspace, org=org, create_ok=True)
    studio.start(Machine.T4)
    print(f"studio started: https://lightning.ai/{org}/{teamspace}/studios/{STUDIO_NAME}", flush=True)


def import_lightning(folder: Path, kaggle: Any, commit: str) -> list[str]:
    """Results downloaded from the Studio's nextplay/results into results/electronics/scale. Returns the steps found."""
    found = []
    for run_file in sorted(folder.glob("run-*.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        step = run["step"]
        if run["exit"] != 0:
            continue
        versions = {}
        for line in (folder / f"versions-{step}.txt").read_text(encoding="utf-8").splitlines():
            name, _, version = line.partition("==")
            versions[name.lower()] = version
        dest = results_dir(step, kaggle.STEPS[step])
        dest.mkdir(parents=True, exist_ok=True)
        for name in select_results([p.name for p in folder.iterdir()]):
            (dest / name).write_bytes((folder / name).read_bytes())
        record = run_record(step, "lightning", commit, datetime.fromtimestamp(run["started"]).astimezone(),
                            run["seconds"] / 3600, run["args"].split(), run["gpu"] if STEPS[step]["gpu"] else None,
                            STEPS[step]["gpus"], versions)  # fmt: skip
        record["estimated_usd"] = 0.0  # free tier
        write_run_file(dest, "lightning", commit, record)
        found.append(step)
    return found


# ---- command line ------------------------------------------------------------------------------------------------


def save(step: str, kaggle: Any, provider: str, commit: str, result: dict[str, Any]) -> None:
    dest = results_dir(step, kaggle.STEPS[step])
    logs = SCRATCH / "remote_out" / step
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "job.log").write_text(result["log_tail"], encoding="utf-8")
    if result["exit"] != 0:
        sys.exit(f"{step} failed (exit {result['exit']}); log tail in {logs / 'job.log'}")
    dest.mkdir(parents=True, exist_ok=True)
    for name, blob in result["blobs"].items():
        (dest / Path(name).name).write_bytes(blob)
    hours = result["seconds"] / 3600
    record = run_record(step, provider, commit, result["started"], hours, result["args"], result["gpu"],
                        result["gpu_count"], result["versions"])  # fmt: skip
    write_run_file(dest, provider, commit, record)
    print(f"{step}: {hours:.2f} h, results in {dest.relative_to(ROOT)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("provider", choices=["modal", "lightning"])
    ap.add_argument("steps", nargs="+", choices=list(STEPS))
    ap.add_argument("--org", default="hmehta2584-org", help="Lightning organisation of the nextplay login")
    ap.add_argument("--teamspace", default="default-project")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; upload and run nothing")
    args = ap.parse_args()

    if git("status", "--porcelain", "src"):
        sys.exit("src/ has uncommitted changes: commit first, so the job's code matches a commit")
    kaggle = load_kaggle_job()
    commit = git("rev-parse", "HEAD")
    bundle = pack_code(commit)
    if not args.dry_run:
        for step in args.steps:
            missing = [str(p) for p in STEPS[step]["inputs"].values() if not Path(p).exists()]
            if missing:
                sys.exit(f"missing inputs for {step}: {missing}")
        if args.provider == "modal":
            env_file = ROOT / "secrets/modal.env"
            if not env_file.exists():
                sys.exit(f"{env_file} not found")
            os.environ.update({k: v for k, v in read_env_file(env_file).items() if k.startswith("MODAL_")})
    print(f"code at {commit[:7]}; {args.provider}: {', '.join(args.steps)}", flush=True)
    if args.provider == "lightning":
        if args.dry_run:
            print(steps_file(kaggle, args.steps))
        else:
            lightning_prepare(kaggle, args.steps, bundle, commit, args.org, args.teamspace)
        return
    for step in args.steps:
        result = modal_step(kaggle, step, bundle, commit, args.dry_run)
        if args.dry_run:
            print(step, json.dumps(result))
        else:
            save(step, kaggle, "modal", commit, result)


if __name__ == "__main__":
    main()
