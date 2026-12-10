"""Keeps the nextplay scale chain going in its Lightning Studio (scripts/lightning_chain.sh runs the steps inside it).

Every 5 minutes: download the Studio's nextplay/chain.log and status; start the Studio again when its free 4-hour
session ended or the chain waits for a fresh one; download the small results (nextplay/results) as steps finish and
import them into results/electronics/scale; stop the Studio when the chain has finished or failed. Every Lightning call
has a timeout and runs with HOME set to the nextplay login folder, so another project's login is never touched.

    nohup caffeinate -i /Volumes/DevTools/venvs/lightning/bin/python -I scripts/lightning_keeper.py >> keeper.out &
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path("/Volumes/DevTools/nextplay-lightning-home")
SCRATCH = Path("/Volumes/DevTools/scratch/nextplay/lightning-keeper")
LIGHTNING = "/Volumes/DevTools/venvs/lightning/bin/lightning"
ORG, TEAMSPACE, STUDIO = "hmehta2584-org", "default-project", "nextplay"
URL = f"lit://{ORG}/{TEAMSPACE}/studios/{STUDIO}/nextplay"
POLL = 300
ENV = {"HOME": str(HOME), "PATH": "/usr/bin:/bin"}


def say(text: str) -> None:
    print(f"{datetime.now():%a %b %d %H:%M} {text}", flush=True)


def run(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, env=ENV, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, check=False
    )


def sdk(action: str) -> str:
    """One Studio call in its own short-lived process (these calls can hang): status, start or stop."""
    code = (
        "from lightning_sdk import Machine, Studio\n"
        f"s = Studio(name='{STUDIO}', teamspace='{TEAMSPACE}', org='{ORG}', create_ok=False)\n"
        + {
            "status": "print(str(s.status))",
            "start": "s.start(Machine.T4); print('started')",
            "stop": "s.stop(); print('stopped')",
        }[action]
    )
    out = run([sys.executable.replace("python3", "python"), "-I", "-c", code], timeout=300)
    return (out.stdout + out.stderr).strip().splitlines()[-1] if (out.stdout + out.stderr).strip() else ""


def fetch(remote: str, local: Path, recursive: bool = False) -> bool:
    cmd = [LIGHTNING, "cp", *(["-r"] if recursive else []), f"{URL}/{remote}", str(local)]
    return run(cmd, timeout=3600).returncode == 0


def import_results(folder: Path) -> list[str]:
    spec = importlib.util.spec_from_file_location("remote_job", ROOT / "scripts/remote_job.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kaggle = module.load_kaggle_job()
    commit = (module.STAGE / "commit.txt").read_text().strip()
    found: list[str] = module.import_lightning(folder, kaggle, commit)
    return found


def main() -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    log, status_file = SCRATCH / "chain.log", SCRATCH / "status"
    began, seen, imported, misses = time.time(), 0, set(), 0
    say("keeper running")
    while True:
        time.sleep(POLL)
        try:
            up = sdk("status").lower().endswith("running")
            have_log = fetch("chain.log", log)
            fetch("status", status_file)
            misses = 0
        except Exception as error:  # noqa: BLE001 - a hiccup must not end a chain that runs for hours
            misses += 1
            say(f"check failed ({misses}): {type(error).__name__}")
            continue
        lines = log.read_text().splitlines() if have_log and log.exists() else []
        for line in lines[seen:]:
            say(f"Studio: {line}")
        seen = len(lines)
        state = status_file.read_text().strip() if status_file.exists() else ""
        if any(" done after " in line or "chain finished" in line for line in lines):
            results = SCRATCH / "results"
            results.mkdir(exist_ok=True)
            if fetch("results/", results, recursive=True):
                nested = results / "results"
                for step in import_results(nested if nested.is_dir() else results):
                    if step not in imported:
                        imported.add(step)
                        say(f"imported {step} into results/electronics/scale")
        try:
            if state == "finished" or state.startswith("failed"):
                if up:
                    sdk("stop")
                say(f"FINISHED chain ({state}); imported {sorted(imported)}")
                return
            if not up and lines:  # the free session ended, or the chain waits for a fresh one
                say(f"starting the Studio again: {sdk('start')}")
            elif up and state.startswith(("waiting", "no-gpu")):
                sdk("stop")
                say(f"Studio stopped to get a fresh session ({state})")
            elif up and not lines and time.time() - began > 2700:
                sdk("stop")
                say("Studio stopped: the chain is not installed in it yet")
        except Exception as error:  # noqa: BLE001
            say(f"ERROR could not change the Studio: {type(error).__name__}")


if __name__ == "__main__":
    main()
