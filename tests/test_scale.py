import json
import subprocess
import sys
import threading
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_eval import make_data

torch = pytest.importorskip("torch")

from nextplay import features, scale  # noqa: E402
from nextplay.embed import encode_all  # noqa: E402
from nextplay.eval.protocol import Data, eval_set, evaluate, popularity_order  # noqa: E402
from nextplay.models import dcn, twotower  # noqa: E402
from nextplay.ranking import final_ranks, ranker_events  # noqa: E402

SMALL = twotower.Config(
    dim=16, hidden=32, batch=64, uniform_negatives=32, max_epochs=1, train_days=None, id_dropout=0.0, temperature=0.2
)


def text_for(n: int) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n, 12)).astype(np.float32)


def items_for(n: int) -> pl.DataFrame:
    return pl.DataFrame({"item": range(n), "store": [f"s{i % 3}" for i in range(n)], "categories": ["a"] * n})


def small_model(data: Data, cfg: twotower.Config = SMALL) -> twotower.TwoTower:
    ids = twotower.vocabulary(data, data.bounds[1][0], 2)
    return scale.make_model(cfg, ids, text_for(data.n_items), "cpu")


# multi-GPU split logic, on CPU ---------------------------------------------------------------------------------


def test_deal_covers_every_batch_once_and_balances() -> None:
    dealt = scale.deal(11, 2)
    assert sorted(b for mine in dealt for b in mine) == list(range(11))
    assert abs(len(dealt[0]) - len(dealt[1])) <= 1
    assert scale.deal(1, 2) == [[0], []]


def test_parallel_encoding_matches_the_single_encoder_and_uses_every_worker() -> None:
    texts = [("x" * (i % 7)) + str(i) for i in range(53)]
    used: list[set[int]] = [set(), set()]

    def make(w: int):  # type: ignore[no-untyped-def]
        def encode(batch: list[str]) -> np.ndarray:
            used[w].add(threading.get_ident())
            return np.array([[len(t), hash(t) % 97] for t in batch], np.float32)

        return encode

    out = np.zeros((len(texts), 2), np.float32)

    def sink(index: np.ndarray, vectors: np.ndarray) -> None:
        out[index] = vectors

    scale.encode_parallel(texts, [make(0), make(1)], batch=4, sink=sink)
    np.testing.assert_array_equal(out, encode_all(texts, make(0), batch=4))
    assert all(used)


# exact evaluation ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 7, 512])
def test_chunked_gpu_ranking_equals_the_protocol_ranking(chunk: int) -> None:
    data = make_data()
    es = eval_set(data, 1)
    model = small_model(data)
    backfill = popularity_order(data, es.cutoff)
    reference = evaluate(twotower.recommender(model, data.available_at), es, backfill)
    chunked = evaluate(scale.exact_recommender(model, data, chunk), es, backfill)
    np.testing.assert_array_equal(chunked.rank, reference.rank)
    assert chunked.coverage_at_10 == reference.coverage_at_10


def test_top_items_match_features_retrieve() -> None:
    data = make_data()
    es = eval_set(data, 1).subset(40)
    model = small_model(data)
    expected, expected_scores = features.retrieve(model, es, 10)
    vectors = model.all_items()
    available = torch.from_numpy(data.available_at)
    items, scores = scale.top_items(model, vectors, available, es, np.arange(len(es.rows)), 10, chunk=9)
    finite = np.isfinite(expected_scores)
    np.testing.assert_allclose(scores[finite], expected_scores[finite], atol=1e-5)
    np.testing.assert_array_equal(items[finite], expected[finite])


def test_step_loss_equals_the_original_batch_loss() -> None:
    data = make_data()
    model = small_model(data)
    rows = np.flatnonzero(data.prior >= 1)[:16]
    uniform = torch.from_numpy(np.random.default_rng(0).choice(data.n_items, 8))
    log_q = torch.randn(data.n_items)
    packed = twotower.histories(data, rows, SMALL.history)
    batch = (*(torch.from_numpy(a) for a in packed), torch.from_numpy(data.item[rows]))
    got = scale.step_loss(model, batch, uniform, log_q)
    assert got.item() == pytest.approx(twotower.batch_loss(model, data, rows, uniform, log_q).item(), rel=1e-5)


def test_training_runs_fixed_epochs_and_stops_on_budget(tmp_path: Path) -> None:
    data = make_data()
    es = eval_set(data, 1)
    cfg = replace(SMALL, seed=3)
    model, stats = scale.train_scale(cfg, data, text_for(data.n_items), es.cutoff, "cpu", epochs=2)
    assert stats["epochs_run"] == 2 and not stats["stopped_by_time_budget"]
    assert stats["events_per_second"] > 0 and stats["steps"] == sum(e["steps"] for e in stats["epoch_log"])
    assert stats["epoch_log"][-1]["loss"] < stats["epoch_log"][0]["loss"] * 1.5
    _, cut = scale.train_scale(cfg, data, text_for(data.n_items), es.cutoff, "cpu", epochs=5, max_seconds=0.0)
    assert cut["stopped_by_time_budget"] and cut["epochs_run"] == 1
    # a checkpoint of the device class loads into the original class
    plain = twotower.TwoTower(cfg, model.ids.numpy(), text_for(data.n_items))
    plain.load_state_dict(model.state_dict())


def test_twotower_command_writes_the_video_games_layout(tmp_path: Path) -> None:
    data = make_data()
    scale.run_twotower(
        data,
        text_for(data.n_items),
        tmp_path,
        SMALL,
        epochs=1,
        seeds=2,
        base=True,
        ranker_days=90,
        resamples=50,
        meta={"code_commit": "test"},
    )
    summary = json.loads((tmp_path / "summary_twotower.json").read_text())
    assert summary["seeds"] == [0, 1] and summary["n_seeds"] == 2 and summary["seed_std_ndcg@10"] is not None
    assert {"system", "window", "config", "coverage@10", "slices", "tuning", "code_commit"} <= set(summary)
    assert summary["scale"]["gpu_hours_training"] > 0
    for name in ("ranks_twotower_s0.parquet", "ranks_twotower_s1.parquet", "twotower_s0.pt", "twotower_base_s1.pt"):
        assert (tmp_path / name).exists()
    vectors = np.load(tmp_path / "item_vectors.npy")
    assert vectors.shape == (data.n_items, SMALL.dim) and vectors.dtype == np.float16
    assert np.load(tmp_path / "queries.npy").shape[1] == SMALL.dim
    assert pl.read_parquet(tmp_path / "ranks_twotower_s0.parquet").columns == ["user", "prior", "cold", "rank"]


# ANN -----------------------------------------------------------------------------------------------------------


def test_recall_at_k_ignores_padding() -> None:
    truth = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    found = np.array([[4, 3, 9, 9], [5, 6, 7, -1]])
    assert scale.recall_at_k(found, truth) == pytest.approx((2 / 4 + 3 / 4) / 2)
    assert scale.recall_at_k(truth, truth) == 1.0


def test_ann_command_in_its_own_process(tmp_path: Path) -> None:
    if find_spec("faiss") is None:
        pytest.skip("faiss is not installed")
    rng = np.random.default_rng(0)
    items = rng.normal(size=(1500, 16)).astype(np.float32)
    items /= np.linalg.norm(items, axis=1, keepdims=True)
    np.save(tmp_path / "item_vectors.npy", items.astype(np.float16))
    np.save(tmp_path / "queries.npy", items[:20])
    np.save(tmp_path / "available_before_cutoff.npy", np.arange(1500) < 1400)
    cmd = [sys.executable, "-m", "nextplay.scale", "--out", str(tmp_path / "o"), "ann", "--vectors", str(tmp_path)]
    done = subprocess.run([*cmd, "--queries", "10"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    report = json.loads((tmp_path / "o" / "ann.json").read_text())
    assert report["items"] == 1400 and report["queries"] == 10
    assert report["points"][0]["index"] == "flat" and report["points"][0]["recall@100"] == 1.0
    assert {"p50_ms", "p95_ms", "build_s", "megabytes"} <= set(report["points"][0])
    assert any(p["index"].startswith("hnsw") for p in report["points"])


# ranker ----------------------------------------------------------------------------------------------------------


def test_ranker_sample_is_seeded_and_inside_the_window() -> None:
    data = make_data()
    cutoff = data.bounds[1][0]
    everything = ranker_events(data, cutoff, 90)
    a = scale.sample_events(data, cutoff, 90, 25, seed=1)
    b = scale.sample_events(data, cutoff, 90, 25, seed=1)
    c = scale.sample_events(data, cutoff, 90, 25, seed=2)
    assert len(a.rows) == 25 and np.array_equal(a.rows, b.rows) and not np.array_equal(a.rows, c.rows)
    assert np.isin(a.rows, everything.rows).all() and a.cutoff == everything.cutoff
    assert len(scale.sample_events(data, cutoff, 90, None, seed=0).rows) == len(everything.rows)
    assert scale.chunks(10, 4) == [(0, 4), (4, 8), (8, 10)]


def test_blocks_of_features_equal_one_pass_and_final_ranks_agree() -> None:
    data = make_data()
    es = eval_set(data, 1).subset(45)
    model = small_model(data)
    table = features.item_table(data, items_for(data.n_items), text_for(data.n_items), es.cutoff)
    backfill = popularity_order(data, es.cutoff)
    whole: list = []  # type: ignore[type-arg]
    scale.featurise_all(model, table, es, 12, retrieve_chunk=5, block=1000, consume=whole.append)
    blocks: list = []  # type: ignore[type-arg]
    scale.featurise_all(model, table, es, 12, retrieve_chunk=4, block=10, consume=blocks.append)
    assert len(whole) == 1 and len(blocks) == 5
    np.testing.assert_array_equal(np.concatenate([p.candidates for p in blocks]), whole[0].candidates)
    np.testing.assert_allclose(np.concatenate([p.x for p in blocks]), whole[0].x, atol=1e-5)
    candidates, scores = features.retrieve(model, es, 12)
    np.testing.assert_array_equal(whole[0].candidates, candidates)

    logits = np.random.default_rng(0).normal(size=whole[0].candidates.shape).astype(np.float32)
    shown = np.zeros(data.n_items, bool)
    tables = [
        scale.chunk_ranks(p, logits[a:b], backfill, shown)
        for p, (a, b) in zip(blocks, scale.chunks(len(es.rows), 10), strict=True)
    ]
    expected, coverage = final_ranks(whole[0], logits, backfill)
    assert pl.concat(tables).equals(expected)
    catalogue = int((data.available_at < data.bounds[1][1]).sum())
    assert shown.sum() / catalogue == pytest.approx(coverage)


def test_ranker_command_end_to_end(tmp_path: Path) -> None:
    data = make_data()
    text, items = text_for(data.n_items), items_for(data.n_items)
    cfg = replace(SMALL, dim=16)
    scale.run_twotower(
        data, text, tmp_path, cfg, epochs=1, base=True, ranker_days=90, resamples=50, meta={"code_commit": "t"}
    )
    es = eval_set(data, 1)
    baseline = pl.read_parquet(tmp_path / "ranks_twotower_s0.parquet")
    scale.run_ranker(
        data,
        items,
        text,
        tmp_path / "ranker",
        tmp_path,
        dcn.Config(cross=1, hidden=(8,), max_epochs=2),
        ranker_days=90,
        train_events=150,
        n_candidates=15,
        block=40,
        retrieve_chunk=16,
        baselines={"twotower": baseline},
        resamples=50,
    )
    out = tmp_path / "ranker"
    two = pl.read_parquet(out / "ranks_two_stage_s0.parquet")
    assert two.height == len(es.rows) and two["user"].to_list() == es.users.tolist()
    summary = json.loads((out / "summary_two_stage.json").read_text())
    assert summary["ranker_events"] == 150 and summary["n_seeds"] == 1 and "all" in summary["slices"]
    assert "two_stage - twotower" in json.loads((out / "differences_two_stage.json").read_text())


def test_encode_parallel_skips_finished_batches() -> None:
    texts = ["a" * n for n in range(1, 11)]
    have = np.zeros(10, dtype=bool)
    have[:4] = True  # the two shortest batches of two are done
    seen: list[int] = []

    def encode(batch: list[str]) -> np.ndarray:
        return np.ones((len(batch), 2), np.float32)

    scale.encode_parallel(texts, [encode], 2, lambda index, vectors: seen.extend(index.tolist()), have=have)
    assert sorted(seen) == list(range(4, 10))
