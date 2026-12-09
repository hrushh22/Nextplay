from pathlib import Path

import numpy as np
import pytest
from test_eval import make_data
from test_serving import make_engine

torch = pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

from nextplay import features  # noqa: E402
from nextplay.models import dcn, twotower  # noqa: E402
from nextplay.serving import artifacts, onnx  # noqa: E402
from nextplay.serving.app import create_app  # noqa: E402
from nextplay.serving.catalog import MemoryCatalog, SqliteCatalog, read_titles  # noqa: E402
from nextplay.serving.engine import Engine, ExactIndex  # noqa: E402
from nextplay.serving.export import export_artifacts  # noqa: E402


def small_run(tmp_path: Path, items: int = 300) -> tuple[Path, twotower.TwoTower, dcn.DCNv2, features.ItemTable]:
    """Synthetic artifacts, read back as torch objects, so the parity tests have trained-shaped models."""
    artifacts.synthetic(tmp_path, items=items, text_dim=8, neighbours=5, dim=16)
    engine = artifacts.load(tmp_path, runtime="torch")
    for p in engine.ranker.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return tmp_path, engine.tower, engine.ranker, engine.table


def test_onnx_matches_torch_on_random_inputs(tmp_path: Path) -> None:
    _, tower, ranker, table = small_run(tmp_path / "a")
    onnx.export(tower, ranker, tmp_path / "onnx")
    ids, text = tower.ids.numpy(), tower.text.numpy()
    models = onnx.OnnxModels(tmp_path / "onnx", ids, text, tower.cfg.history)
    rng = np.random.default_rng(0)
    for length in (1, 2, 7, 25):
        history = rng.integers(0, len(ids), length).astype(np.int64)
        np.testing.assert_allclose(models.query(history), tower.users_from([history]).numpy(), atol=1e-5)
    x = rng.normal(size=(40, len(features.NAMES))).astype(np.float32)
    np.testing.assert_allclose(models.logits(x), dcn.predict(ranker, x[None])[0], atol=1e-5)


def test_onnx_engine_gives_the_torch_recommendations(tmp_path: Path) -> None:
    folder, *_ = small_run(tmp_path)
    torch_engine = artifacts.load(folder, runtime="torch")
    onnx_engine = artifacts.load(folder, runtime="onnx")
    assert onnx_engine.onnx is not None and torch_engine.onnx is None
    rng = np.random.default_rng(1)
    for _ in range(10):
        history = rng.integers(0, 300, rng.integers(1, 12)).tolist()
        a = torch_engine.recommend(history, 1_700_000_000_000, k=10)
        b = onnx_engine.recommend(history, 1_700_000_000_000, k=10)
        assert [h.item for h in a] == [h.item for h in b]
        np.testing.assert_allclose([h.score for h in a], [h.score for h in b], atol=1e-4)


def test_explanations(tmp_path: Path) -> None:
    folder, *_ = small_run(tmp_path)
    engine = artifacts.load(folder)
    history = [3, 7, 11]
    plain = engine.recommend(history, 1_700_000_000_000, k=5)
    hits, timings = engine.recommend_timed(history, 1_700_000_000_000, None, 5, explain=True)
    assert [h.item for h in plain] == [h.item for h in hits] and all(h.why is None for h in plain)
    assert "explain_ms" in timings
    for h in hits:
        assert h.why is not None
        assert h.why["source"] == "two_tower" and h.why["nearest_history_item"] in history
        groups = h.why["top_groups"]
        assert len(groups) == 3 and {g["group"] for g in groups} <= set(features.GROUPS)
        assert [g["logit_drop"] for g in groups] == sorted((g["logit_drop"] for g in groups), reverse=True)


def test_zeroing_a_group_matches_a_direct_ranker_call() -> None:
    data = make_data()
    tower, ranker, engine, table = make_engine(data, oversample=data.n_items)
    history = np.array([1, 2, 3], dtype=np.int64)
    now = int(table.available_at.max()) + 1
    items, scores = engine.retrieve(history, now)
    assert len(items) > 3
    block = engine.block(history, now, now, items, scores)
    logits = engine.score(block)
    why = engine.explain(history, items, block, logits, np.array([0]), top=len(features.GROUPS))[0]
    zeroed = block[:1].copy()
    cols = [features.NAMES.index(f) for f in features.GROUPS["popularity"]]
    zeroed[:, cols] = 0.0
    expected = float(logits[0] - dcn.predict(ranker, zeroed[None])[0][0])
    got = {g["group"]: g["logit_drop"] for g in why["top_groups"]}
    assert got["popularity"] == pytest.approx(expected, abs=1e-4)


def test_catalogs_agree(tmp_path: Path) -> None:
    rows = [(1, "one"), (5, "five"), (9, "nine")]
    for cat in (MemoryCatalog(), SqliteCatalog(tmp_path / "c.sqlite"), SqliteCatalog(":memory:")):
        assert cat.count() == 0 and cat.titles([1]) == {}
        cat.load(rows)
        cat.load([(5, "FIVE")])
        assert cat.count() == 3
        assert cat.titles([5, 9, 2]) == {5: "FIVE", 9: "nine"} and cat.titles([]) == {}
    # PostgresCatalog needs a server; the compose stack exercises it


def test_service_titles_and_why(tmp_path: Path) -> None:
    folder, *_ = small_run(tmp_path)
    cat = MemoryCatalog((i, f"Title {i}") for i in range(300))
    client = TestClient(create_app(artifacts.load(folder), catalog=cat))
    r = client.post("/recommend", json={"history": [3, 7], "k": 3, "explain": True}).json()
    assert all(i["title"] == f"Title {i['item']}" and "why" in i for i in r["items"])
    assert "explain_ms" in r["timings"]
    plain = client.post("/recommend", json={"history": [3, 7], "k": 3}).json()
    assert all("why" not in i for i in plain["items"])
    client.post("/events", json={"user": "u", "item": 3})
    got = client.get("/recommend", params={"user": "u", "k": 3, "explain": "true"}).json()
    assert all("why" in i for i in got["items"])


def test_export_roundtrip(tmp_path: Path) -> None:
    _, tower, ranker, table = small_run(tmp_path / "src")
    calibrator = dcn.Calibrator(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.2, 1.0]))
    titles = [f"Thing\t{i}" for i in range(len(table.count))]
    out = export_artifacts(tmp_path / "out", tower, ranker, calibrator, table, titles=titles)
    assert (out / "tower.onnx").exists() and (out / "ranker.onnx").exists()
    assert dict(read_titles(out / "titles.tsv"))[4] == "Thing 4"
    loaded = artifacts.load(out)  # item vectors were computed from the tower
    stored = tower.all_items().numpy().astype(np.float16).astype(np.float32)  # as saved
    reference = Engine(tower, ranker, calibrator, table, ExactIndex(stored))
    history = [2, 9, 40]
    a = loaded.recommend(history, 1_700_000_000_000, k=8)
    b = reference.recommend(history, 1_700_000_000_000, k=8)
    assert [h.item for h in a] == [h.item for h in b]
    np.testing.assert_allclose([h.probability for h in a], [h.probability for h in b], atol=1e-3)
    with pytest.raises(AssertionError):
        export_artifacts(tmp_path / "bad", tower, ranker, calibrator, table, titles=["x"])
