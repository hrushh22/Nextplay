"""Write evals/holdout.lock: the code commit, a hash of the code, and the sha256 of every frozen settings file.

    python scripts/holdout_lock.py --category Video_Games          # write the lock
    python scripts/holdout_lock.py --category Video_Games --check  # verify it

The holdout is scored once, after this file is committed. The runners (`--window holdout`) refuse to start unless
the code in the job and the settings files they read still match the lock. The files are the validation results
(summary_*.json, tuning_*.json) and split.json of the category, outside the test/ and holdout/ folders. The code hash
is taken over `src/` as committed, so a later commit that leaves `src/` alone does not break the lock.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nextplay import frozen  # noqa: E402


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def settings(category_dir: str) -> list[Path]:
    found = git("ls-files", f"results/{category_dir}").splitlines()
    keep = []
    for name in found:
        path = Path(name)
        if path.parts[2] in ("test", "holdout"):
            continue
        if path.name == "split.json" or (path.name.startswith(("summary_", "tuning_")) and path.suffix == ".json"):
            keep.append(ROOT / path)
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--category", required=True)
    ap.add_argument("--check", action="store_true", help="verify the existing lock instead of writing one")
    ap.add_argument("--force", action="store_true", help="replace an existing lock (a re-run, to be reported as one)")
    args = ap.parse_args()
    category_dir = args.category.lower()
    if args.check:
        lock = frozen.verify_lock(ROOT)
        print(f"lock matches: code {lock['code_commit']}, {len(lock['files'])} files")
        return
    target = ROOT / frozen.LOCK
    if target.exists() and not args.force:
        sys.exit(f"{frozen.LOCK} exists; the holdout is scored once. Use --force only for a reported re-run")
    files = settings(category_dir)
    if not files:
        sys.exit(f"no settings files found under results/{category_dir}")
    if git("status", "--porcelain", "src", *[str(f.relative_to(ROOT)) for f in files]):
        sys.exit("src/ or a settings file has uncommitted changes: commit first")
    commit = git("rev-parse", "HEAD")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit, "src"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
        lock = frozen.write_lock(ROOT, commit, files, src=Path(tmp) / "src")
    print(f"wrote {frozen.LOCK}: code {commit}, {len(lock['files'])} files")


if __name__ == "__main__":
    main()
