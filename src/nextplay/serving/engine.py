"""The two-stage recommender as a service object: encode the history, search the item index, build the ranker's
features with the same code as offline evaluation, score, calibrate.

`Engine.recommend` must give the same list as the offline pipeline for the same user and time. The feature-parity
test in tests/test_serving.py checks that.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

from nextplay import features
from nextplay.models import dcn, twotower

if TYPE_CHECKING:
    from nextplay.serving.onnx import OnnxModels

Ints = NDArray[np.int64]
Floats = NDArray[np.float32]


class Index(Protocol):
    def search(self, queries: Floats, n: int) -> tuple[NDArray[np.int64], Floats]:
        """Top `n` items per query by inner product: (ids, scores), best first."""


class ExactIndex:
    """Brute-force inner-product search. Fast enough for a catalogue of 100K items; the reference for the others."""

    def __init__(self, vectors: Floats) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, queries: Floats, n: int) -> tuple[NDArray[np.int64], Floats]:
        scores = queries @ self.vectors.T
        n = min(n, scores.shape[1])
        top = np.argpartition(-scores, n - 1, axis=1)[:, :n]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
        ids = np.take_along_axis(top, order, axis=1).astype(np.int64)
        return ids, np.take_along_axis(scores, ids, axis=1)


class HnswIndex:
    """FAISS HNSW. Imported lazily: on macOS faiss and torch each bundle their own OpenMP runtime and must not be
    loaded together, so tests on a Mac use ExactIndex."""

    def __init__(self, vectors: Floats, m: int = 32, ef_search: int = 256, ef_construction: int = 200) -> None:
        import faiss

        self.index = faiss.IndexHNSWFlat(vectors.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.index.hnsw.efSearch = ef_search
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, queries: Floats, n: int) -> tuple[NDArray[np.int64], Floats]:
        scores, ids = self.index.search(np.ascontiguousarray(queries, dtype=np.float32), n)
        return ids.astype(np.int64), scores


def rss_bytes() -> int:
    """Resident memory of this process (Linux; 0 elsewhere)."""
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return 0


@dataclass
class Hit:
    item: int
    score: float  # the ranker's logit
    probability: float  # calibrated chance that this is the user's next item, among the candidates shown
    why: dict[str, Any] | None = None  # only when explanations were asked for


class Engine:
    def __init__(
        self,
        tower: twotower.TwoTower,
        ranker: dcn.DCNv2,
        calibrator: dcn.Calibrator,
        table: features.ItemTable,
        index: Index,
        candidates: int = 200,
        oversample: int = 64,
        onnx: OnnxModels | None = None,
        vectors: NDArray[np.floating[Any]] | None = None,
    ) -> None:
        """`onnx`: run the user tower and the ranker with onnxruntime instead of torch. `vectors`: item vectors for
        the "nearest history item" explanation (may be a float16 memory map)."""
        tower.eval()
        ranker.eval()
        self.tower, self.ranker, self.calibrator, self.table = tower, ranker, calibrator, table
        self.index, self.candidates, self.oversample = index, candidates, oversample
        self.onnx, self.vectors = onnx, vectors
        self.load_stats: dict[str, float] = {}  # set by artifacts.load: index build seconds and index memory

    def encode(self, history: Ints) -> Floats:
        if self.onnx is not None:
            return self.onnx.query(history)
        out: Floats = self.tower.users_from([history]).numpy()
        return out

    def score(self, block: Floats) -> Floats:
        """Ranker logits for a (candidates, features) block."""
        if self.onnx is not None:
            return self.onnx.logits(block)
        logits: Floats = dcn.predict(self.ranker, block[None])[0]
        return logits

    def retrieve(self, history: Ints, now: int) -> tuple[Ints, Floats]:
        """The best `candidates` items by two-tower score that are available at `now` and not in the history."""
        query = self.encode(history)
        ids, scores = self.index.search(query, self.candidates + len(history) + self.oversample)
        ids, scores = ids[0], scores[0]
        keep = (ids >= 0) & (self.table.available_at[np.maximum(ids, 0)] <= now) & ~np.isin(ids, history)
        return ids[keep][: self.candidates], scores[keep][: self.candidates]

    def block(self, history: Ints, now: int, previous: int, items: Ints, scores: Floats) -> Floats:
        """The ranker's input for one user's candidates: (candidates, len(features.NAMES))."""
        block = features.event_block(self.table, history, now, previous, items, scores)
        both = features.covisitation(self.table, [history], items[None, :])[0]
        for name, column in (("covis_recent", 0), ("covis_newest", 1)):
            block[:, features.NAMES.index(name)] = both[:, column]
        return block

    def rank(self, history: Ints, now: int, previous: int, items: Ints, scores: Floats) -> Floats:
        return self.score(self.block(history, now, previous, items, scores))

    def explain(
        self, history: Ints, items: Ints, block: Floats, logits: Floats, order: Ints, top: int = 3
    ) -> list[dict[str, Any]]:
        """For each ranked candidate in `order`: the history item whose vector is most similar, the retrieval source
        and rank, and the feature groups whose removal (set to zero) lowers the logit most. One extra ranker call
        over len(GROUPS) x len(order) rows."""
        groups = list(features.GROUPS)
        rows = block[order]
        zeroed = np.repeat(rows[None], len(groups), axis=0)
        for g, name in enumerate(groups):
            zeroed[g][:, [features.NAMES.index(f) for f in features.GROUPS[name]]] = 0.0
        drops = logits[order][None, :] - self.score(zeroed.reshape(-1, rows.shape[1])).reshape(len(groups), -1)
        recent = history[-20:]
        out: list[dict[str, Any]] = []
        for j, i in enumerate(order):
            why: dict[str, Any] = {"source": "two_tower", "retrieval_rank": int(i)}
            if self.vectors is not None:
                sims = np.asarray(self.vectors[recent], dtype=np.float32) @ np.asarray(
                    self.vectors[items[i]], dtype=np.float32
                )
                best = int(np.argmax(sims))
                why["nearest_history_item"] = int(recent[best])
                why["nearest_similarity"] = float(sims[best])
            ranked = np.argsort(-drops[:, j], kind="stable")[:top]
            why["top_groups"] = [{"group": groups[g], "logit_drop": float(drops[g, j])} for g in ranked]
            out.append(why)
        return out

    def recommend(
        self, history: Sequence[int], now: int, previous: int | None = None, k: int = 10, explain: bool = False
    ) -> list[Hit]:
        """`history`: the user's earlier items, oldest first (at least one). `now`: request time in ms.
        `previous`: time of the user's latest event in ms (defaults to `now`)."""
        return self.recommend_timed(history, now, previous, k, explain)[0]

    def recommend_timed(
        self, history: Sequence[int], now: int, previous: int | None = None, k: int = 10, explain: bool = False
    ) -> tuple[list[Hit], dict[str, float]]:
        """Like `recommend`, plus milliseconds spent in each stage (and `explain_ms` with `explain`)."""
        past = np.asarray(history, dtype=np.int64)
        t0 = time.perf_counter()
        items, scores = self.retrieve(past, now)
        t1 = time.perf_counter()
        if len(items) == 0:
            return [], {"retrieve_ms": (t1 - t0) * 1000, "rank_ms": 0.0}
        block = self.block(past, now, now if previous is None else previous, items, scores)
        logits = self.score(block)
        order = np.argsort(-logits, kind="stable")[:k]
        probability = self.calibrator(dcn.sigmoid(logits[order]))
        hits = [Hit(int(items[i]), float(logits[i]), float(p)) for i, p in zip(order, probability, strict=True)]
        t2 = time.perf_counter()
        timings = {"retrieve_ms": (t1 - t0) * 1000, "rank_ms": (t2 - t1) * 1000}
        if explain:
            for hit, why in zip(hits, self.explain(past, items, block, logits, order), strict=True):
                hit.why = why
            timings["explain_ms"] = (time.perf_counter() - t2) * 1000
        return hits, timings

    def popular(self, now: int, k: int = 10) -> list[Hit]:
        """For a user with no history: the most popular items of the last 30 days that exist at `now`."""
        counts = np.where(self.table.available_at <= now, self.table.count_30d, -1.0)
        top = np.argsort(-counts, kind="stable")[:k]
        return [Hit(int(i), float(counts[i]), 0.0) for i in top]


def save_calibrator(path: Path, calibrator: dcn.Calibrator) -> None:
    np.savez(path, x=calibrator.x, y=calibrator.y)


def load_calibrator(path: Path) -> dcn.Calibrator:
    with np.load(path) as f:
        return dcn.Calibrator(f["x"], f["y"])
