import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from nextplay import features

ROOT = Path(__file__).resolve().parents[1]


def load_script() -> Any:
    spec = importlib.util.spec_from_file_location("export_demo", ROOT / "scripts" / "export_demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["export_demo"] = module
    spec.loader.exec_module(module)
    return module


demo = load_script()


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    out = tmp_path_factory.mktemp("bundle")
    objects = demo.synthetic_objects(n=400)
    tower, ranker, calibrator, table, titles = objects
    demo.build_bundle(out, tower, ranker, calibrator, table, titles, size=300, now_ms=1_700_000_000_000, synthetic=True)
    return out, objects


def test_bundle_round_trips(built: tuple[Path, Any]) -> None:
    out, (tower, _, _, table, titles) = built
    bundle = demo.load_bundle(out)
    m = bundle["manifest"]
    assert m["synthetic"] is True and "SYNTHETIC" in m["label"]
    assert m["items"] == 300 == len(bundle["items"]["titles"]) == len(bundle["items"]["ids"])
    ids = np.array(bundle["items"]["ids"])
    assert [titles[i] for i in ids] == bundle["items"]["titles"]
    assert (np.diff(table.count[ids]) <= 0).all()  # most popular first
    expected = tower.all_items().numpy()[ids]
    assert np.abs(bundle["vectors"] - expected).max() < 2e-3  # float16
    assert bundle["hist"].shape == (300, m["hidden"]) and bundle["text"].shape == (300, m["text_dim"])
    for name, spec in m["files"].items():
        assert (out / name).stat().st_size == np.dtype(spec["dtype"]).itemsize * int(np.prod(spec["shape"]))
    # nothing but ids, titles and model-derived arrays: no user data of any kind
    assert {p.name for p in out.iterdir()} == set(m["files"]) | {
        "manifest.json",
        "items.json",
        "tower.onnx",
        "ranker.onnx",
    }
    assert set(json.loads((out / "items.json").read_text())) == {"ids", "titles"}


def test_size_budget(built: tuple[Path, Any]) -> None:
    assert demo.total_bytes(built[0]) < demo.MAX_BYTES


def test_feature_block_matches_training_features(built: tuple[Path, Any]) -> None:
    """The bundle's per-item inputs reproduce features.event_block and features.covisitation (no approximation is
    active for this synthetic size: text is narrower than the PCA limit and every co-visitation row fits)."""
    out, (_, _, _, table, _) = built
    bundle = demo.load_bundle(out)
    ids = np.array(bundle["items"]["ids"])
    history = np.array([3, 40, 7, 120, 55, 9])
    query = bundle["vectors"][history[-1]]
    items, x = demo.feature_block(bundle, history, query)
    names = bundle["manifest"]["feature_names"]
    original = ids[items]
    block = features.event_block(
        table,
        ids[history],
        int(bundle["manifest"]["now_ms"]),
        int(bundle["manifest"]["now_ms"]),
        original,
        (bundle["vectors"] @ query)[items],
    )
    both = features.covisitation(table, [ids[history]], original[None, :])[0]
    block[:, features.NAMES.index("covis_recent")] = both[:, 0]
    block[:, features.NAMES.index("covis_newest")] = both[:, 1]
    assert names == list(features.NAMES)
    assert np.abs(x - block).max() < 0.03  # float16 storage of counts, ages, text and weights


def test_onnx_graphs_match_torch(built: tuple[Path, Any]) -> None:
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    out, (tower, ranker, _, _, _) = built
    bundle = demo.load_bundle(out)
    ids = np.array(bundle["items"]["ids"])
    tower_session = ort.InferenceSession(str(out / "tower.onnx"), providers=["CPUExecutionProvider"])
    for history in ([5], [5, 9, 1], list(range(20))):
        got = tower_session.run(None, {"x": bundle["hist"][history]})[0]
        # the same float16-rounded inputs through the torch tower
        with torch.no_grad():
            want = demo.HistoryGraph(tower)(torch.from_numpy(bundle["hist"][history])).numpy()
        assert np.abs(got - want).max() < 1e-4
        # and the original tower on the original item ids, within float16 error
        full = tower.users_from([ids[history]]).numpy()
        assert np.abs(got - full).max() < 5e-3
    ranker_session = ort.InferenceSession(str(out / "ranker.onnx"), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(37, len(features.NAMES))).astype(np.float32)
    with torch.no_grad():
        want = ranker(torch.from_numpy(x)).numpy()
    assert np.abs(ranker_session.run(None, {"features": x})[0] - want).max() < 1e-4


def test_reference_recommender_runs(built: tuple[Path, Any]) -> None:
    pytest.importorskip("onnxruntime")
    bundle = demo.load_bundle(built[0])
    result = demo.reference_recommend(bundle, [3, 40, 7], k=10)
    assert len(result) == 10 and len({r["item"] for r in result}) == 10
    assert not {r["item"] for r in result} & {3, 40, 7}
    assert all(0.0 <= r["probability"] <= 1.0 for r in result)
