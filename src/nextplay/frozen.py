"""Refit mode: frozen settings from the committed validation results, and the holdout lock.

For the test and holdout windows a system is refit with the settings chosen on validation and nothing is tuned. The
settings are read from the repository's committed `summary_*.json` and `tuning_*.json` files. The holdout also needs
`evals/holdout.lock`, written by `scripts/holdout_lock.py`, which records the code and the sha256 of every settings
file; a runner in holdout mode refuses to start unless the code and the files it reads still match.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = {"val": 1, "test": 2, "holdout": 3}
LOCK = Path("evals/holdout.lock")
ALLCAT = re.compile(r"_allcat$")


def is_allcat(path: Path) -> bool:
    """Whether a rank file holds the all-catalogue (S1) ranks; those never count as a system's seeds."""
    return bool(ALLCAT.search(path.stem))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hash(src: Path) -> str:
    """One hash over the relative paths and bytes of every file below `src` (bytecode caches left out)."""
    digest = hashlib.sha256()
    for path in sorted(p for p in src.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(src).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def write_lock(root: Path, commit: str, files: list[Path], src: Path | None = None) -> dict[str, Any]:
    """Record the code commit, a hash of the code, and the sha256 of every frozen settings file (paths below root)."""
    lock = {
        "code_commit": commit,
        "code_sha256": code_hash(src or root / "src"),
        "files": {f.relative_to(root).as_posix(): sha256_file(f) for f in sorted(files)},
    }
    target = root / LOCK
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8")
    return lock


def verify_lock(root: Path) -> dict[str, Any]:
    """Return the lock if the code and every listed file match it; otherwise raise."""
    path = root / LOCK
    if not path.exists():
        raise RuntimeError(f"{LOCK} is missing: the holdout is scored only after the lock is written")
    lock: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if code_hash(root / "src") != lock["code_sha256"]:
        raise RuntimeError(f"the code does not match {LOCK} (locked at {lock['code_commit']})")
    for name, digest in lock["files"].items():
        file = root / name
        if not file.exists() or sha256_file(file) != digest:
            raise RuntimeError(f"{name} does not match {LOCK}")
    return lock


class Frozen:
    """Reads a refit's settings from the committed validation results below `folder` (results/<category>)."""

    def __init__(self, folder: Path, window: str, root: Path = ROOT) -> None:
        self.folder, self.window, self.root = folder, window, root
        self.lock = verify_lock(root) if window == "holdout" else None
        self.used: list[str] = []

    def read(self, relative: str) -> Any:
        path = self.folder / relative
        name = path.resolve().relative_to(self.root.resolve()).as_posix()
        if self.lock is not None:
            if name not in self.lock["files"]:
                raise RuntimeError(f"{name} is not in {LOCK}")
            if sha256_file(path) != self.lock["files"][name]:
                raise RuntimeError(f"{name} does not match {LOCK}")
        self.used.append(name)
        return json.loads(path.read_text(encoding="utf-8"))

    def record(self) -> dict[str, Any]:
        lock = {"lock_commit": self.lock["code_commit"]} if self.lock else {}
        return {"window": self.window, "settings": sorted(set(self.used))} | lock


def commit_from_env() -> str:
    return os.environ.get("NEXTPLAY_COMMIT", "local")


def same_setting(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two config records agree on everything but the name and the seed."""
    return {k: v for k, v in a.items() if k not in ("name", "seed")} == {
        k: v for k, v in b.items() if k not in ("name", "seed")
    }


def peak_epochs(log: list[dict[str, float]], metric: str) -> int:
    """Epochs to train for so that training ends at the validation peak: its 0-indexed epoch + 1 (first maximum)."""
    return max(range(len(log)), key=lambda i: (log[i][metric], -i)) + 1


def epochs_for(summary: dict[str, Any], seed: int, metric: str) -> tuple[int, str]:
    """A fixed epoch count for a refit, and the rule that gave it.

    Per seed, if the validation outputs record that seed's training curve (`seed_logs`, or a tuning run of the chosen
    setting with that seed): the peak of that curve. Otherwise the peak of the chosen setting's tuning curve."""
    logs = summary.get("seed_logs", {})
    if str(seed) in logs:
        return peak_epochs(logs[str(seed)], metric), "seed_validation_peak"
    runs = [e for e in summary.get("tuning", []) if same_setting(e["config"], summary["config"])]
    if not runs:
        raise ValueError("the chosen setting is not in its tuning record")
    for run in runs:
        if run["config"].get("seed", 0) == seed:
            return peak_epochs(run["epochs"], metric), "seed_validation_peak"
    return peak_epochs(runs[0]["epochs"], metric), "chosen_setting_tuning_curve"


def epoch_record(summary: dict[str, Any], seeds: tuple[int, ...], metric: str) -> dict[str, Any]:
    """The per-seed counts and rules, as stored in a refit's summary."""
    found = {s: epochs_for(summary, s, metric) for s in seeds}
    return {
        "metric": metric,
        "epochs": {str(s): n for s, (n, _) in found.items()},
        "rules": {str(s): rule for s, (_, rule) in found.items()},
    }
