"""Prepare the static site: copy results JSON into site/data/ and check that every number the pages show has a source.

    python scripts/build_site.py              # copy results, write site/data/index.json, check the pages
    python scripts/build_site.py --check      # only check the pages and the constants
    python scripts/build_site.py --vendor-ort # (CI, needs network) fetch pinned onnxruntime-web into site/vendor/ort

A number in a page is allowed in three ways only:
  1. inside an element with `data-n="<file under results/>:<key>.<key>..."` (and `data-fmt`): the browser fills it from
     site/data/, and this script checks that the key path leads to a number;
  2. a whole number below 100, or a year;
  3. a token listed in site/constants.json, with the file that states it. The token must appear in that file.
Tables and charts are built by the scripts from site/data/ and carry no typed numbers.

Sections for results that do not exist yet (test verdicts, TIGER, A/B replay, drift, LLM reranker, scale track,
serving latency) are listed as pending in site/data/index.json; the pages show them as pending.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SITE = ROOT / "site"
FORMATS = {"int", "f2", "f3", "f4", "f5", "pct1", "pct2", "ms1", "ms2"}
MAX_FILE = 2_000_000

# section id -> glob patterns under results/ that make it ready (any match)
SECTIONS: dict[str, list[str]] = {
    "test_verdicts": ["**/verdicts.json"],
    "test_results": ["video_games/test/**/summary_*.json", "**/summaries_test.json"],
    "holdout_results": ["video_games/holdout/**/summary_*.json"],
    "ab_replay": ["**/ab_replay.json"],
    "drift": ["**/analysis_test.json"],
    "tiger": ["video_games/**/differences_tiger.json", "video_games/**/semantic_ids.json"],
    "llm_reranker": ["**/summary_llm.json"],
    "scale_track": ["electronics/**/summary_*.json", "electronics/**/ann.json"],
    "serving_latency": ["serving/*.json"],
}

ORT_VERSION = "1.31.1"
ORT_INTEGRITY = "sha512-5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
ORT_FILES = ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")

REF = re.compile(r"<(?P<tag>\w+)[^>]*\bdata-n=\"(?P<ref>[^\"]+)\"(?P<attrs>[^>]*)>.*?</(?P=tag)>", re.DOTALL)
FMT = re.compile(r"data-fmt=\"([^\"]+)\"")
NUMBER = re.compile(r"(?<![\w.@-])\d+(?:,\d{3})*(?:\.\d+)?%?")
METRIC_NAME = re.compile(r"[A-Za-z]+@\d+")


def json_files() -> list[Path]:
    return sorted(p for p in RESULTS.rglob("*.json") if p.stat().st_size <= MAX_FILE)


def resolve(ref: str, results: Path = RESULTS) -> float | str:
    """The number a `file:key.key` reference points at, or an error string."""
    file, _, path = ref.partition(":")
    target = results / file
    if not target.is_file():
        return f"{ref}: no such file under results/"
    node: Any = json.loads(target.read_text(encoding="utf-8"))
    for key in path.split("."):
        if isinstance(node, list) and key.isdigit() and int(key) < len(node):
            node = node[int(key)]
        elif isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return f"{ref}: key '{key}' not found"
    if isinstance(node, bool) or not isinstance(node, int | float):
        return f"{ref}: not a number"
    return float(node)


def check_html(html: str, results: Path = RESULTS, constants: dict[str, str] | None = None) -> list[str]:
    """Problems in one page: references that do not resolve, and typed numbers with no source."""
    constants = constants or {}
    problems = []
    for match in REF.finditer(html):
        value = resolve(match["ref"], results)
        if isinstance(value, str):
            problems.append(value)
        fmt = FMT.search(match["attrs"])
        if fmt is None or fmt[1] not in FORMATS:
            problems.append(f"{match['ref']}: missing or unknown data-fmt")
    text = REF.sub(" ", html)
    text = re.sub(r"<(script|style)\b.*?</\1>|<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>|&#?\w+;", " ", text)
    text = METRIC_NAME.sub(" ", text)
    for token in NUMBER.findall(text):
        plain = token.rstrip("%")
        if token == plain and "," not in plain and "." not in plain and (int(plain) < 100 or 1900 <= int(plain) < 2100):
            continue
        if token not in constants:
            problems.append(f"number '{token}' has no source: use data-n or add it to site/constants.json")
    return problems


def check_constants(constants: dict[str, str], root: Path = ROOT) -> list[str]:
    problems = []
    for token, source in constants.items():
        path = root / source
        if not path.is_file():
            problems.append(f"constant '{token}': source {source} does not exist")
        elif token not in path.read_text(encoding="utf-8"):
            problems.append(f"constant '{token}': not found in {source}")
    return problems


def load_constants(site: Path = SITE) -> dict[str, str]:
    path = site / "constants.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def check_site(site: Path = SITE, results: Path = RESULTS, root: Path = ROOT) -> list[str]:
    constants = load_constants(site)
    problems = check_constants(constants, root)
    for page in sorted(site.glob("*.html")):
        problems += [f"{page.name}: {p}" for p in check_html(page.read_text(encoding="utf-8"), results, constants)]
    return problems


def gather(site: Path = SITE, results: Path = RESULTS) -> dict[str, Any]:
    """Copy every results JSON into site/data/ (same relative path) and write site/data/index.json."""
    data = site / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    files = [p for p in sorted(results.rglob("*.json")) if p.stat().st_size <= MAX_FILE]
    names = []
    for p in files:
        rel = p.relative_to(results).as_posix()
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, data / rel)
        names.append(rel)
    sections = {}
    for section, patterns in SECTIONS.items():
        found = sorted({p.relative_to(results).as_posix() for pattern in patterns for p in results.glob(pattern)})
        sections[section] = {"status": "ready" if found else "pending", "files": found}
    index = {"files": names, "sections": sections}
    (data / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return index


def vendor_ort(site: Path = SITE) -> None:
    """Fetch onnxruntime-web at the pinned version, check the tarball's sha512, copy the runtime files."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["npm", "pack", f"onnxruntime-web@{ORT_VERSION}", "--silent"], cwd=tmp, check=True)
        tarball = next(Path(tmp).glob("*.tgz"))
        digest = "sha512-" + base64.b64encode(hashlib.sha512(tarball.read_bytes()).digest()).decode()
        if digest != ORT_INTEGRITY:
            sys.exit(f"onnxruntime-web tarball integrity mismatch:\n  expected {ORT_INTEGRITY}\n  got      {digest}")
        out = site / "vendor" / "ort"
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball) as tar:
            for name in ORT_FILES:
                member = tar.extractfile(f"package/dist/{name}")
                assert member is not None, name
                (out / name).write_bytes(member.read())
    print(f"vendored onnxruntime-web {ORT_VERSION} into {out}")


def main() -> None:
    if "--vendor-ort" in sys.argv:
        vendor_ort()
        return
    if "--check" not in sys.argv:
        index = gather()
        ready = [s for s, v in index["sections"].items() if v["status"] == "ready"]
        print(f"copied {len(index['files'])} result files; ready sections: {', '.join(ready) or 'none'}")
    problems = check_site()
    print("\n".join(problems) or "every number in the pages has a source")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
