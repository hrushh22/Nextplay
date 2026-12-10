import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_eval import make_data
from test_ranking import SMALL, items_for, text_for

torch = pytest.importorskip("torch")

from nextplay import features  # noqa: E402
from nextplay.models import dcn, twotower  # noqa: E402
from nextplay.serving import catalog, export  # noqa: E402


def test_export_job_writes_artifacts_and_a_real_labelled_bundle(tmp_path: Path) -> None:
    data = make_data()
    n = data.n_items
    items = items_for(n).with_columns(pl.Series("title", [f"Game {i}" for i in range(n)]))
    text = text_for(n)
    cutoff = data.bounds[1][0]
    tower = twotower.TwoTower(SMALL, twotower.vocabulary(data, cutoff, 2), text)
    width = len(features.NAMES)
    ranker = dcn.DCNv2(dcn.Config(), torch.zeros(width), torch.ones(width))
    tower_file = {"config": SMALL.to_json(), "state": tower.state_dict()}
    ranker_file = {"config": ranker.cfg.to_json(), "state": ranker.state_dict()}
    config = SMALL.to_json()
    summary = {
        "config": config,
        "tuning": [{"config": config | {"seed": 0}, "epochs": [{"epoch": 0, "recall@100": 0.2}]}],
    }
    record = export.run(
        data, items, text, tower_file, ranker_file, summary, tmp_path, size=min(40, n), label="test label",
        train_events=2000,
    )  # fmt: skip
    for name in ("tower.pt", "ranker.pt", "tower.onnx", "ranker.onnx", "calibrator.npz", "titles.tsv"):
        assert (tmp_path / "artifacts" / name).exists(), name
    titles = [t for _, t in catalog.read_titles(tmp_path / "artifacts" / catalog.TITLES_FILE)]
    assert titles == [f"Game {i}" for i in range(n)]
    manifest = json.loads((tmp_path / "demo" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is False and manifest["label"] == "test label"
    assert manifest["items"] == record["items_in_demo"] == min(40, n)
    assert manifest["now_ms"] == cutoff
    shown = json.loads((tmp_path / "demo" / "items.json").read_text(encoding="utf-8"))
    assert set(shown) == {"ids", "titles"}  # ids and titles only
    assert json.loads((tmp_path / "export.json").read_text(encoding="utf-8"))["weights"]["tower"] == "twotower_s0.pt"
    assert np.isfinite(np.asarray(record["calibrator_points"])).all()
