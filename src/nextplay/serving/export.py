"""Write a trained run in the layout `artifacts.load` reads, for the service to serve.

    from nextplay.serving.export import export_artifacts
    export_artifacts(Path("artifacts/video_games"), tower, ranker, calibrator, table, titles=titles)

The output holds the torch checkpoints, the ONNX graphs of the user tower and the ranker, the item table, the
calibrator, the item vectors and, if given, the display titles. Like all real artifacts it stays on the drive.

As a job (`python -m nextplay.serving.export --out DIR`, step "export" in scripts/kaggle_job.py) it loads the
validation-window two-tower (twotower_s0.pt) and DCN-v2 (dcn_s0.pt) that the "twotower" and "ranker" jobs saved,
refits the calibrator the way the ranker job did (the ranker job does not save it), writes the full artifacts to
DIR/artifacts and the in-browser demo bundle to DIR/demo. Only item ids, titles and model values go in the bundle.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray

from nextplay import features
from nextplay.eval.protocol import Data, eval_set, load_data, popularity_order
from nextplay.frozen import commit_from_env
from nextplay.models import dcn, twotower
from nextplay.ranking import CANDIDATES, RANKER_DAYS, chosen_retriever, featurise, ranker_events
from nextplay.serving import artifacts, catalog


def export_artifacts(
    out: Path,
    tower: twotower.TwoTower,
    ranker: dcn.DCNv2,
    calibrator: dcn.Calibrator,
    table: features.ItemTable,
    vectors: NDArray[np.float32] | None = None,
    titles: Sequence[str] | None = None,
) -> Path:
    """`vectors`: the item vectors the index is built from, (items, dim); computed with `tower.all_items()` if
    omitted. `titles`: one display title per item id, written for the catalogue. Returns `out`."""
    n = len(table.count)
    if vectors is None:
        with torch.no_grad():
            vectors = tower.eval().all_items().numpy()
    assert len(vectors) == n, f"{len(vectors)} item vectors for {n} items"
    assert titles is None or len(titles) == n, f"{len(titles or [])} titles for {n} items"
    artifacts.save(out, tower, ranker, calibrator, table, vectors)
    if titles is not None:
        catalog.write_titles(out / catalog.TITLES_FILE, titles)
    return out


def load_models(
    tower_file: dict[str, Any], ranker_file: dict[str, Any], text: NDArray[np.float32]
) -> tuple[twotower.TwoTower, dcn.DCNv2]:
    """The checkpoints written by retrieval.py and ranking.py, back as models."""
    tower = twotower.TwoTower(twotower.Config(**tower_file["config"]), tower_file["state"]["ids"].numpy(), text)
    tower.load_state_dict(tower_file["state"], strict=False)  # the frozen text input is not in the checkpoint
    cfg = dcn.Config(**{**ranker_file["config"], "hidden": tuple(ranker_file["config"]["hidden"])})
    state = ranker_file["state"]
    ranker = dcn.DCNv2(cfg, state["mean"], state["std"])
    ranker.load_state_dict(state)
    return tower.eval(), ranker.eval()


def refit_calibrator(
    data: Data,
    items: pl.DataFrame,
    text: NDArray[np.float32],
    retriever_summary: dict[str, Any],
    ranker: dcn.DCNv2,
    *,
    seed: int = 0,
    train_events: int | None = 120_000,
) -> dcn.Calibrator:
    """The calibrator of ranking.py's seed `seed`: an older two-tower (fixed epochs, trained only on events before the
    ranker's period) gives the candidates and features of the ranker's events; users with id % 10 == 1 were held out
    from the ranker, and the isotonic map is fitted on its scores for them."""
    cutoff = eval_set(data, 1).cutoff
    base_cutoff = cutoff - RANKER_DAYS * features.DAY_MS
    retriever, epochs = chosen_retriever(retriever_summary)
    base_cfg = replace(retriever, seed=seed, max_epochs=epochs, name="base")
    base, _ = twotower.train(base_cfg, data, text, base_cutoff, None, popularity_order(data, cutoff))
    learn = featurise(
        base,
        features.item_table(data, items, text, base_cutoff),
        ranker_events(data, cutoff, RANKER_DAYS, train_events),
        CANDIDATES,
    )
    held = learn.take(learn.es.users % 10 == 1)
    return dcn.fit_calibrator(dcn.sigmoid(dcn.predict(ranker, held.x)), held.labels)


def build_demo(
    out: Path,
    tower: twotower.TwoTower,
    ranker: dcn.DCNv2,
    calibrator: dcn.Calibrator,
    table: features.ItemTable,
    titles: list[str],
    *,
    size: int,
    now_ms: int,
    label: str,
    script: Path | None = None,
) -> dict[str, Any]:
    """Write the in-browser bundle with scripts/export_demo.py (loaded from `script`, next to src by default)."""
    path = script or Path(__file__).resolve().parents[3] / "scripts" / "export_demo.py"
    spec = importlib.util.spec_from_file_location("export_demo", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest: dict[str, Any] = module.build_bundle(
        out, tower, ranker, calibrator, table, titles, size=size, now_ms=now_ms, synthetic=False, label=label
    )
    return manifest


def run(
    data: Data,
    items: pl.DataFrame,
    text: NDArray[np.float32],
    tower_file: dict[str, Any],
    ranker_file: dict[str, Any],
    retriever_summary: dict[str, Any],
    out: Path,
    *,
    size: int = 20_000,
    label: str = "",
    meta: dict[str, Any] | None = None,
    script: Path | None = None,
    train_events: int | None = 120_000,
) -> dict[str, Any]:
    """Artifacts to out/artifacts, the demo bundle to out/demo, a record to out/export.json."""
    tower, ranker = load_models(tower_file, ranker_file, text)
    cutoff = eval_set(data, 1).cutoff
    table = features.item_table(data, items, text, cutoff)
    calibrator = refit_calibrator(data, items, text, retriever_summary, ranker, train_events=train_events)
    titles = items.sort("item")["title"].to_list()
    export_artifacts(out / "artifacts", tower, ranker, calibrator, table, titles=titles)
    manifest = build_demo(
        out / "demo", tower, ranker, calibrator, table, titles, size=size, now_ms=cutoff, label=label, script=script
    )
    demo_bytes = sum(p.stat().st_size for p in (out / "demo").iterdir() if p.is_file())
    record = {
        "weights": {"tower": "twotower_s0.pt", "ranker": "dcn_s0.pt", "window": "validation (window 1)"},
        "calibrator": "refit on held-out users (id % 10 == 1) of the ranker's events, base two-tower seed 0",
        "items_total": len(titles),
        "items_in_demo": manifest["items"],
        "demo_bytes": demo_bytes,
        "calibrator_points": len(calibrator.x),
    } | (meta or {})
    (out / "export.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--text", type=Path, help="item_text.npy (found if omitted)")
    ap.add_argument("--checkpoints", type=Path, help="folder with twotower_s0.pt, dcn_s0.pt, summary_twotower.json")
    ap.add_argument("--size", type=int, default=20_000, help="items in the demo bundle (the most popular)")
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(args.text or next(inputs.rglob("item_text.npy"))).astype(np.float32)

    def find(name: str) -> Path:
        return next((args.checkpoints or inputs).rglob(name))

    torch.set_num_threads(os.cpu_count() or 4)
    tower_file = torch.load(find("twotower_s0.pt"), weights_only=False)
    ranker_file = torch.load(find("dcn_s0.pt"), weights_only=False)
    summary = json.loads(find("summary_twotower.json").read_text(encoding="utf-8"))
    items = pl.read_parquet(folder / "items.parquet")
    label = (
        "Real models: two-tower and DCN-v2 trained on Amazon Reviews 2023 Video Games, events before the validation "
        "window. The demo holds only item ids, titles and model values, no reviews or users."
    )
    meta = {"code_commit": commit_from_env(), "torch": torch.__version__}
    record = run(
        load_data(folder, split), items, text, tower_file, ranker_file, summary, args.out,
        size=args.size, label=label, meta=meta,
    )  # fmt: skip
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
