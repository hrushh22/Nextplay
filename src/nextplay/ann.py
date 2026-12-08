"""Approximate nearest-neighbour trade-offs for the item vectors: recall against exact search, latency, memory.

Latency is single-threaded, one query at a time, as a serving process would see it.

    python -m nextplay.ann <items.npy> <queries.npy> <report.json>

It runs as its own process: faiss and torch each bundle an OpenMP runtime, and loading both into one process
crashes on macOS.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats32 = NDArray[np.float32]


def benchmark(items: Floats32, queries: Floats32, k: int = 100) -> dict[str, Any]:
    import faiss as _faiss

    faiss: Any = _faiss  # its bundled stubs do not match the C++ constructors
    faiss.omp_set_num_threads(1)
    k = min(k, len(items))  # asking for more neighbours than items returns padding that distorts recall
    d = items.shape[1]
    exact = faiss.IndexFlatIP(d)
    exact.add(items)
    truth = exact.search(queries, k)[1]
    ip = faiss.METRIC_INNER_PRODUCT
    nlist = max(1, min(1024, len(items) // 40))

    def hnsw() -> Any:
        index = faiss.IndexHNSWFlat(d, 32, ip)
        index.hnsw.efConstruction = 200
        index.add(items)
        return index

    def ivf(pq: bool) -> Any:
        quantizer = faiss.IndexFlatIP(d)
        kind = (faiss.IndexIVFPQ, (16, 8)) if pq else (faiss.IndexIVFFlat, ())
        index = kind[0](quantizer, d, nlist, *kind[1], ip)
        index.train(items)
        index.add(items)
        return index

    families: list[tuple[str, Any, str, list[int]]] = [
        ("flat", lambda: exact, "", [0]),
        ("hnsw32", hnsw, "efSearch", [128, 192, 256, 384, 512]),
        ("ivf_flat", lambda: ivf(False), "nprobe", [4, 16, 64, 128]),
        ("ivf_pq16", lambda: ivf(True), "nprobe", [4, 16, 64, 128]),
    ]
    if len(items) < 10_000:  # too few points to train the compressed index's codebooks
        families = [f for f in families if f[0] != "ivf_pq16"]
    points = []
    for name, build, knob, values in families:
        started = time.time()
        index = build()
        built = time.time() - started
        size = len(faiss.serialize_index(index))
        for value in values:
            if knob == "efSearch":
                index.hnsw.efSearch = value
            elif knob == "nprobe":
                index.nprobe = min(value, nlist)
            times, found = [], []
            for q in queries:
                t = time.perf_counter()
                found.append(index.search(q[None], k)[1][0])
                times.append((time.perf_counter() - t) * 1000)
            recall = np.mean([len(np.intersect1d(f, t)) / k for f, t in zip(found, truth, strict=True)])
            point = {
                "index": name,
                knob or "setting": value,
                f"recall@{k}": float(recall),
                "p50_ms": float(np.percentile(times, 50)),
                "p95_ms": float(np.percentile(times, 95)),
                "build_s": round(built, 1),
                "megabytes": round(size / 1e6, 1),
            }
            points.append(point)
            print(point, flush=True)
    return {"items": len(items), "dim": d, "queries": len(queries), "k": k, "points": points}


def main() -> None:
    items, queries, out = (Path(a) for a in sys.argv[1:4])
    report = benchmark(np.load(items), np.load(queries))
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
