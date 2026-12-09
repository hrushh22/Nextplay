"""Write a trained run in the layout `artifacts.load` reads, for the service to serve.

    from nextplay.serving.export import export_artifacts
    export_artifacts(Path("artifacts/video_games"), tower, ranker, calibrator, table, titles=titles)

The output holds the torch checkpoints, the ONNX graphs of the user tower and the ranker, the item table, the
calibrator, the item vectors and, if given, the display titles. Like all real artifacts it stays on the drive.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from nextplay import features
from nextplay.models import dcn, twotower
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
