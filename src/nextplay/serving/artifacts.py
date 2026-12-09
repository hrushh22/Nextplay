"""Saving and loading what the service needs, and a generator of synthetic artifacts of any catalogue size.

Real artifacts are built from a trained run and stay on the drive: they derive from review data that has no
redistribution licence. Synthetic ones have the same shapes and cost, so latency and memory can be measured at
137K or 1.6M items without any of that data.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import sparse

from nextplay import features
from nextplay.models import dcn, twotower
from nextplay.serving import onnx
from nextplay.serving.engine import Engine, ExactIndex, HnswIndex, Index, load_calibrator, rss_bytes, save_calibrator

Floats = NDArray[np.float32]


def save(
    out: Path,
    tower: twotower.TwoTower,
    ranker: dcn.DCNv2,
    calibrator: dcn.Calibrator,
    table: features.ItemTable,
    vectors: Floats,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": tower.cfg.to_json(), "state": tower.state_dict()}, out / "tower.pt")
    torch.save({"config": ranker.cfg.to_json(), "state": ranker.state_dict()}, out / "ranker.pt")
    save_calibrator(out / "calibrator.npz", calibrator)
    np.savez(
        out / "items.npz",
        count=table.count,
        count_30d=table.count_30d,
        count_7d=table.count_7d,
        available_at=table.available_at,
        store=table.store,
        category=table.category,
        text=table.text.astype(np.float16),
    )
    sparse.save_npz(out / "similar.npz", table.similar)
    np.save(out / "vectors.npy", vectors.astype(np.float16))
    onnx.export(tower, ranker, out)
    (out / "meta.json").write_text(json.dumps({"items": len(vectors), "dim": vectors.shape[1]}), encoding="utf-8")


def load(directory: Path, index: str = "exact", runtime: str = "onnx") -> Engine:
    """`index`: exact or hnsw. `runtime`: onnx (onnxruntime for the user tower and the ranker; the files are written
    next to the checkpoints if missing) or torch (the reference path)."""
    tower_file = torch.load(directory / "tower.pt", weights_only=False)
    ranker_file = torch.load(directory / "ranker.pt", weights_only=False)
    with np.load(directory / "items.npz") as f:
        table = features.ItemTable(
            count=f["count"],
            count_30d=f["count_30d"],
            count_7d=f["count_7d"],
            available_at=f["available_at"],
            store=f["store"],
            category=f["category"],
            text=f["text"].astype(np.float32),
            similar=sparse.load_npz(directory / "similar.npz").tocsr(),
        )
    cfg = twotower.Config(**tower_file["config"])
    tower = twotower.TwoTower(cfg, tower_file["state"]["ids"].numpy(), table.text)
    tower.load_state_dict(tower_file["state"], strict=False)  # the frozen text input is not in the checkpoint
    rcfg = dcn.Config(**{**ranker_file["config"], "hidden": tuple(ranker_file["config"]["hidden"])})
    state = ranker_file["state"]
    ranker = dcn.DCNv2(rcfg, state["mean"], state["std"])
    ranker.load_state_dict(state)
    vectors = np.load(directory / "vectors.npy").astype(np.float32)
    before, started = rss_bytes(), time.perf_counter()
    chosen: Index = HnswIndex(vectors) if index == "hnsw" else ExactIndex(vectors)
    built = time.perf_counter() - started
    # HNSW copies the vectors and adds its links; the exact index keeps the array it is given
    index_bytes = max(rss_bytes() - before, 0) if index == "hnsw" else vectors.nbytes
    session = None
    if runtime == "onnx":
        if not (directory / onnx.TOWER_FILE).exists():
            onnx.export(tower, ranker, directory)
        session = onnx.OnnxModels(directory, tower.ids.numpy(), tower.text.numpy(), cfg.history)
    engine = Engine(
        tower,
        ranker,
        load_calibrator(directory / "calibrator.npz"),
        table,
        chosen,
        onnx=session,
        vectors=np.load(directory / "vectors.npy", mmap_mode="r"),
    )
    engine.load_stats = {"index_build_seconds": built, "index_bytes": float(index_bytes)}
    return engine


def synthetic(out: Path, items: int, text_dim: int = 32, neighbours: int = 20, dim: int = 64, seed: int = 0) -> None:
    """Random weights and statistics with the right shapes. Item vectors are random, so retrieval is meaningless;
    the cost of every stage is what it would be for a catalogue of this size."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cfg = twotower.Config(dim=dim)
    text = rng.normal(size=(items, text_dim)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    tower = twotower.TwoTower(cfg, np.zeros(items, np.int64), text)  # every ID is the shared UNK vector
    width = len(features.NAMES)
    ranker = dcn.DCNv2(dcn.Config(), torch.zeros(width), torch.ones(width))
    popularity = rng.zipf(1.5, items).astype(np.float32).clip(max=10_000)
    rows = np.repeat(np.arange(items), neighbours)
    similar = sparse.csr_matrix(
        (rng.random(items * neighbours).astype(np.float32), (rows, rng.integers(0, items, items * neighbours))),
        shape=(items, items),
    )
    table = features.ItemTable(
        count=popularity,
        count_30d=(popularity * 0.1).astype(np.float32),
        count_7d=(popularity * 0.03).astype(np.float32),
        available_at=np.zeros(items, np.int64),
        store=rng.integers(0, max(items // 20, 1), items).astype(np.int64),
        category=rng.integers(0, 200, items).astype(np.int64),
        text=text,
        similar=similar,
    )
    vectors = rng.normal(size=(items, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    identity = dcn.Calibrator(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    save(out, tower, ranker, identity, table, vectors)
