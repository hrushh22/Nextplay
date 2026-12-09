from pathlib import Path

import numpy as np
import pytest
from test_eval import make_data
from test_ranking import SMALL, items_for, text_for

torch = pytest.importorskip("torch")

from nextplay import features  # noqa: E402
from nextplay.eval.protocol import Data, eval_set  # noqa: E402
from nextplay.models import dcn, twotower  # noqa: E402
from nextplay.serving.engine import Engine, ExactIndex  # noqa: E402


def make_engine(data: Data, oversample: int) -> tuple[twotower.TwoTower, dcn.DCNv2, Engine, features.ItemTable]:
    torch.manual_seed(0)
    tower = twotower.TwoTower(SMALL, twotower.vocabulary(data, eval_set(data, 1).cutoff, 2), text_for(data.n_items))
    width = len(features.NAMES)
    ranker = dcn.DCNv2(dcn.Config(hidden=(8,)), torch.zeros(width), torch.ones(width))
    for p in ranker.parameters():  # random but fixed weights, so the ranker does something
        torch.nn.init.normal_(p, std=0.3)
    table = features.item_table(data, items_for(data.n_items), text_for(data.n_items), eval_set(data, 1).cutoff)
    index = ExactIndex(tower.all_items().numpy())
    identity = dcn.Calibrator(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    return tower, ranker, Engine(tower, ranker, identity, table, index, candidates=30, oversample=oversample), table


def test_pack_matches_histories() -> None:
    data = make_data()
    rows = np.flatnonzero(data.prior >= 2)[:15]
    expected = twotower.histories(data, rows, 4)
    lists = [data.item[data.user_start[data.user[r]] : data.user_start[data.user[r]] + data.prior[r]] for r in rows]
    for a, b in zip(twotower.pack(lists, 4), expected, strict=True):
        assert a.tolist() == b.tolist()


def test_serving_gives_the_offline_list() -> None:
    data = make_data()
    es = eval_set(data, 1).subset(25)
    tower, ranker, engine, table = make_engine(data, oversample=data.n_items)
    candidates, scores = features.retrieve(tower, es, 30)
    offline = dcn.predict(ranker, features.build(es, table, candidates, scores))
    for i, row in enumerate(es.rows):
        previous = int(data.ts[data.user_start[data.user[row]] + data.prior[row] - 1])
        history = es.history(i)
        hits = engine.recommend(history.tolist(), int(data.ts[row]), previous, k=10)
        order = np.argsort(-offline[i], kind="stable")[:10]
        assert [h.item for h in hits] == candidates[i][order].tolist()
        np.testing.assert_allclose([h.score for h in hits], offline[i][order], rtol=1e-4, atol=1e-5)
        assert all(0.0 <= h.probability <= 1.0 for h in hits)


def test_serving_never_shows_history_or_unavailable_items() -> None:
    data = make_data()
    _, _, engine, table = make_engine(data, oversample=64)
    row = int(np.flatnonzero(data.prior >= 3)[0])
    history = data.item[data.user_start[data.user[row]] : data.user_start[data.user[row]] + data.prior[row]]
    now = int(data.ts[row])
    hits = engine.recommend(history.tolist(), now)
    assert hits and not {h.item for h in hits} & set(history.tolist())
    assert all(table.available_at[h.item] <= now for h in hits)


def test_service_roundtrip(tmp_path: Path) -> None:
    from fakeredis import FakeRedis
    from fastapi.testclient import TestClient

    from nextplay.serving import artifacts
    from nextplay.serving.app import create_app
    from nextplay.serving.store import MemoryLog, RedisStore

    artifacts.synthetic(tmp_path, items=500, text_dim=8, neighbours=5, dim=16)
    engine = artifacts.load(tmp_path)
    log = MemoryLog()
    client = TestClient(create_app(engine, RedisStore(FakeRedis()), log))
    assert client.get("/health").json()["items"] == 500
    cold = client.get("/recommend", params={"user": "u1", "k": 5}).json()
    assert cold["source"] == "popular" and len(cold["items"]) == 5
    for item in (3, 7, 11):
        assert client.post("/events", json={"user": "u1", "item": item}).json() == {"stored": True}
    warm = client.get("/recommend", params={"user": "u1", "k": 5}).json()
    assert warm["source"] == "two_stage" and len(warm["items"]) == 5
    assert not {3, 7, 11} & {h["item"] for h in warm["items"]}
    assert set(warm["timings"]) == {"retrieve_ms", "rank_ms"} and log.count() == 3
    stateless = client.post("/recommend", json={"history": [3, 7, 11], "k": 5}).json()
    assert [h["item"] for h in stateless["items"]] == [h["item"] for h in warm["items"]]
    assert client.post("/recommend", json={"history": []}).status_code == 422
