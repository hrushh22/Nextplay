"""Scale track (X1): the same system on Amazon Electronics, 1.6M items.

    python -m nextplay.scale --out <folder> embed     bge-small text vectors for every item, on all GPUs (fp16)
    python -m nextplay.scale --out <folder> twotower  train on a GPU, exact evaluation over the whole catalogue
    python -m nextplay.scale --out <folder> ann       Flat / HNSW / IVF-PQ at 1.6M items (CPU, its own process)
    python -m nextplay.scale --out <folder> ranker    two-stage protocol of ranking.py, sampled training events

Settings come from the Video_Games runs; nothing is tuned here. The two-tower runs a fixed number of epochs, and the
ranker uses the architecture chosen on Video_Games. torch is imported inside the functions that need it, so the `ann`
step never loads torch and faiss into one process (macOS libomp crash).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from nextplay.eval.protocol import (
    Data,
    EvalSet,
    Ints,
    K,
    Recommender,
    Scores,
    eval_set,
    evaluate,
    finalize,
    load_data,
    popularity_order,
)
from nextplay.parallel import visible_devices

if TYPE_CHECKING:
    from torch import Tensor

    from nextplay import ranking
    from nextplay.models import dcn, twotower

Floats32 = NDArray[np.float32]
DAY_MS = 86_400_000
RANKER_DAYS = 183
# Video_Games results: results/video_games/twotower/summary_twotower.json and ranker/summary_two_stage.json
CHOSEN_RETRIEVER: dict[str, Any] = {"temperature": 0.2, "train_days": 365, "id_dropout": 0.3}
CHOSEN_RANKER: dict[str, Any] = {"cross": 1, "hidden": (64, 32)}


# ----------------------------------------------------------------------------------------------------------------
# 1. Embeddings on several GPUs
# ----------------------------------------------------------------------------------------------------------------


def deal(n_batches: int, workers: int) -> list[list[int]]:
    """Batch numbers per worker, dealt round-robin. Batches come sorted by text length, so every worker gets the same
    mix of short and long ones."""
    return [list(range(w, n_batches, workers)) for w in range(workers)]


def encode_parallel(
    texts: Sequence[str],
    encoders: Sequence[Callable[[list[str]], Floats32]],
    batch: int,
    sink: Callable[[Ints, Floats32], None],
    log_every: int = 200,
    have: NDArray[np.bool_] | None = None,
) -> None:
    """Encode `texts` with one thread per encoder (one per GPU). Texts are batched by length; each batch's vectors go to
    `sink(row numbers, vectors)` as soon as they exist, so nothing but the sink's own storage grows. Batches whose rows
    are all marked in `have` (a stopped run's finished vectors) are skipped."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    starts = list(range(0, len(order), batch))
    todo = [b for b, s in enumerate(starts) if have is None or not have[order[s : s + batch]].all()]
    skipped = len(starts) - len(todo)
    started, done, lock = time.time(), [skipped], threading.Lock()

    def work(encode: Callable[[list[str]], Floats32], mine: list[int]) -> None:
        for b in mine:
            index = order[starts[b] : starts[b] + batch]
            sink(index, encode([texts[i] for i in index]))
            with lock:
                done[0] += 1
                if (done[0] - skipped) % log_every == 1:
                    print(f"{done[0] * batch:,}/{len(texts):,} in {time.time() - started:.0f}s", flush=True)

    with ThreadPoolExecutor(len(encoders)) as pool:
        futures = [
            pool.submit(work, e, [todo[i] for i in mine])
            for e, mine in zip(encoders, deal(len(todo), len(encoders)), strict=True)
        ]
        for f in futures:
            f.result()


def gpu_encoders(devices: Sequence[str]) -> tuple[list[Callable[[list[str]], Floats32]], int]:
    """One bge-small replica per device in fp16, each with its own tokenizer (fast tokenizers are not thread-safe).
    Same model, revision, CLS pooling and unit length as embed.py."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from nextplay.embed import MAX_TOKENS, MODEL, REVISION

    def make(device: str) -> Callable[[list[str]], Floats32]:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        model = AutoModel.from_pretrained(MODEL, revision=REVISION).to(device=device, dtype=dtype).eval()

        # Apple's GPU builds a graph per input shape and holds the memory: use a few lengths and release the cache
        multiple, calls = 64 if device == "mps" else None, [0]

        def encode(texts: list[str]) -> Floats32:
            calls[0] += 1
            if multiple and calls[0] % 100 == 0:
                torch.mps.empty_cache()
            inputs = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                pad_to_multiple_of=multiple,
                return_tensors="pt",
            )
            with torch.inference_mode():
                cls = model(**inputs.to(device)).last_hidden_state[:, 0].float()
            return np.asarray(torch.nn.functional.normalize(cls, dim=1).cpu().numpy(), np.float32)

        return encode

    encoders = [make(d) for d in devices]
    return encoders, 384  # bge-small hidden size


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def run_embed(folder: Path, out: Path, batch: int, devices: list[str] | None = None) -> None:
    """item_text.npy (float16, row i = item i) and embed.json, written through a memory map."""
    import torch
    import transformers

    from nextplay.embed import MAX_TOKENS, MODEL, REVISION

    items = pl.read_parquet(folder / "items.parquet", columns=["item", "text"]).sort("item")
    assert items["item"].to_list() == list(range(items.height)), "item ids must be 0..n-1"
    texts = items["text"].to_list()
    del items
    devices = devices or visible_devices()  # every CUDA GPU; else NEXTPLAY_DEVICE (mps) or the CPU
    started = time.time()
    encoders, dim = gpu_encoders(devices)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "item_text.npy"
    have = None
    if path.exists() and np.load(path, mmap_mode="r").shape == (len(texts), dim):
        target = np.lib.format.open_memmap(path, mode="r+")
        have = np.asarray((target != 0).any(axis=1))  # unit vectors, so an all-zero row was never written
        print(f"resuming: {int(have.sum()):,} vectors already on disk", flush=True)
    else:
        target = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(texts), dim))

    def sink(index: Ints, vectors: Floats32) -> None:
        target[index] = vectors.astype(np.float16)

    encode_parallel(texts, encoders, batch, sink, have=have)
    target.flush()
    meta = {
        "model": MODEL,
        "revision": REVISION,
        "max_tokens": MAX_TOKENS,
        "shape": [len(texts), dim],
        "dtype": "float16 weights and activations on GPU, float32 normalisation, stored float16",
        "devices": devices,
        "batch": batch,
        "resumed_vectors": 0 if have is None else int(have.sum()),
        "sha256": sha256_of(path),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"),
        "seconds": round(time.time() - started),
    }
    (out / "embed.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------
# 2. Two-tower on a device
# ----------------------------------------------------------------------------------------------------------------


@cache
def device_model_class() -> type[twotower.TwoTower]:
    """twotower.TwoTower with every tensor it creates placed on the model's own device (the original builds some on
    the CPU). Same parameters and checkpoint layout, so a checkpoint loads into either class."""
    import torch
    import torch.nn.functional as F

    from nextplay.models import twotower

    class DeviceTwoTower(twotower.TwoTower):
        def item_input(self, items: Tensor, drop_ids: bool) -> Tensor:
            ids = self.ids[items]
            if drop_ids and self.cfg.id_dropout > 0:
                ids = ids.masked_fill(torch.rand(len(ids), device=ids.device) < self.cfg.id_dropout, 0)
            text = self.text[items].float()
            return torch.cat([self.id_embedding(ids), self.text_projection(text)], dim=1)

        def user_vectors(self, x: Tensor, segment: Tensor, position: Tensor, newest: Tensor, n: int) -> Tensor:
            dev = x.device
            h = x + self.position(position)
            a = self.attention(h).squeeze(1)
            neg_inf = torch.full((n,), float("-inf"), device=dev)
            top = neg_inf.scatter_reduce(0, segment, a.detach(), reduce="amax", include_self=True)
            w = torch.exp(a - top[segment])
            w = w / torch.zeros(n, device=dev).index_add(0, segment, w)[segment]
            pooled = torch.zeros(n, h.shape[1], device=dev).index_add(0, segment, h * w.unsqueeze(1))
            return F.normalize(self.user_mlp(torch.cat([pooled, h[newest]], dim=1)), dim=1)

        @torch.no_grad()  # type: ignore[untyped-decorator]
        def all_items(self, chunk: int = 65536) -> Tensor:
            n = len(self.ids)
            dev = self.ids.device
            parts = [torch.arange(i, min(i + chunk, n), device=dev) for i in range(0, n, chunk)]
            return torch.cat([self.item_vectors(self.item_input(b, False)) for b in parts])

        def encode(self, packed: tuple[Ints, Ints, Ints, Ints], n: int) -> Tensor:
            dev = self.ids.device
            items, segment, position, newest = (torch.from_numpy(a).to(dev) for a in packed)
            return self.user_vectors(self.item_input(items, False), segment, position, newest, n)

    return DeviceTwoTower


def make_model(cfg: twotower.Config, ids: Ints, text: Floats32, device: str) -> twotower.TwoTower:
    """A two-tower on `device`; the frozen text vectors are kept in float16 there (1.6M x 384 = 1.2 GB)."""
    model = device_model_class()(cfg, ids, text)
    model.text = model.text.half()
    moved: twotower.TwoTower = model.to(device)
    return moved


def chosen_config(summary: Path | None = None, **overrides: Any) -> twotower.Config:
    """The Video_Games two-tower settings (from its summary json when given, else the recorded values)."""
    from nextplay.models import twotower

    config = (
        json.loads(summary.read_text(encoding="utf-8"))["config"]
        if summary
        else twotower.Config().to_json() | CHOSEN_RETRIEVER
    )
    return replace(twotower.Config(**config), **overrides)


def step_loss(model: twotower.TwoTower, batch: tuple[Tensor, ...], uniform: Tensor, log_q: Tensor) -> Tensor:
    """twotower.batch_loss for a batch already packed and moved to the model's device."""
    import torch
    import torch.nn.functional as F

    cfg = model.cfg
    hist, segment, position, newest, targets = batch
    n, n_hist = len(targets), len(hist)
    unique, inverse = torch.unique(torch.cat([hist, targets, uniform]), return_inverse=True)
    x = model.item_input(unique, drop_ids=True)
    users = model.user_vectors(x[inverse[:n_hist]], segment, position, newest, n)
    candidates = torch.cat([targets, uniform])
    logits = users @ model.item_vectors(x[inverse[n_hist:]]).T / cfg.temperature
    if cfg.logq:
        logits = logits - log_q[candidates]
    same = targets.unsqueeze(1) == candidates.unsqueeze(0)
    same[:, :n] &= ~torch.eye(n, dtype=torch.bool, device=same.device)
    logits = logits.masked_fill(same, float("-inf"))
    return F.cross_entropy(logits, torch.arange(n, device=logits.device))


def prefetch(make: Callable[[], Any], depth: int = 6) -> Any:
    """Yield what `make()` yields, produced by a background thread (batch packing overlaps the GPU step)."""
    q: queue.Queue[Any] = queue.Queue(depth)
    stop = threading.Event()
    end = object()

    def produce() -> None:
        try:
            for item in make():
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
        finally:
            q.put(end)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    try:
        while (item := q.get()) is not end:
            yield item
    finally:
        stop.set()
        while not q.empty():
            q.get_nowait()


def train_scale(
    cfg: twotower.Config,
    data: Data,
    text: Floats32,
    cutoff: int,
    device: str,
    epochs: int,
    max_seconds: float | None = None,
) -> tuple[twotower.TwoTower, dict[str, Any]]:
    """Train for exactly `epochs` epochs (or until `max_seconds` of training), on events before `cutoff`. No monitor,
    no early stopping, no tuning. Returns the model and a log with throughput."""
    import torch

    from nextplay.models import twotower

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    rows = twotower.training_rows(data, cutoff, cfg.train_days)
    available = data.available_at < cutoff
    log_q = twotower.candidate_log_q(data, data.item[rows], available, cfg.batch, cfg.uniform_negatives).to(device)
    pool = np.flatnonzero(available)
    model = make_model(cfg, twotower.vocabulary(data, cutoff, cfg.id_min_count), text, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    pin = device.startswith("cuda")

    def to_device(a: Any) -> Tensor:
        t = torch.from_numpy(a)
        return t.pin_memory().to(device, non_blocking=True) if pin else t  # MPS: moved by the main thread

    def epoch_batches(order: Ints) -> Any:
        for start in range(0, len(order) - cfg.batch + 1, cfg.batch):
            r = order[start : start + cfg.batch]
            packed = twotower.histories(data, r, cfg.history)
            yield (*(to_device(a) for a in (*packed, data.item[r])), to_device(rng.choice(pool, cfg.uniform_negatives)))

    log: list[dict[str, float]] = []
    steps, seen, began, stopped = 0, 0, time.time(), False
    for epoch in range(epochs):
        order = rng.permutation(rows)
        model.train()
        losses: list[Tensor] = []
        started = time.time()
        for packed in prefetch(partial(epoch_batches, order)):
            # MPS is not thread-safe, so off CUDA the producer thread stays on the CPU and the copy happens here
            *batch, uniform = packed if pin else tuple(a.to(device) for a in packed)
            loss = step_loss(model, tuple(batch), uniform, log_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            steps, seen = steps + 1, seen + cfg.batch
            if max_seconds is not None and time.time() - began > max_seconds:
                stopped = True
                break
        mean = float(torch.stack(losses).mean()) if losses else float("nan")
        log.append({"epoch": epoch, "loss": mean, "seconds": time.time() - started, "steps": len(losses)})
        print(f"{cfg.name} seed {cfg.seed}: " + ", ".join(f"{k} {v:.4g}" for k, v in log[-1].items()), flush=True)
        if stopped:
            break
    seconds = time.time() - began
    stats = {
        "epochs_requested": epochs,
        "epochs_run": len(log),
        "stopped_by_time_budget": stopped,
        "steps": steps,
        "train_events_per_epoch": int(len(rows)),
        "events_seen": seen,
        "train_seconds": seconds,
        "events_per_second": seen / max(seconds, 1e-9),
        "device": device,
        "epoch_log": log,
    }
    return model, stats


# ----------------------------------------------------------------------------------------------------------------
# 3. Exact retrieval over the whole catalogue, in chunks
# ----------------------------------------------------------------------------------------------------------------


def mask_scores(scores: Tensor, available: Tensor, ts: Ints, histories: Sequence[Ints]) -> None:
    """In place: -inf for items not yet available at each event's time and for items in the user's history."""
    import torch

    dev = scores.device
    scores.masked_fill_(available.unsqueeze(0) > torch.from_numpy(ts).to(dev).unsqueeze(1), float("-inf"))
    lengths = np.array([len(h) for h in histories])
    if lengths.sum():
        rows = torch.from_numpy(np.repeat(np.arange(len(histories)), lengths)).to(dev)
        cols = torch.from_numpy(np.concatenate(histories).astype(np.int64)).to(dev)
        scores[rows, cols] = float("-inf")


def top_items(
    model: twotower.TwoTower, vectors: Tensor, available: Tensor, es: EvalSet, index: Ints, n: int, chunk: int
) -> tuple[Ints, Floats32]:
    """Top `n` items per event among those available at the event's time and not in the history, best first."""
    import torch

    n = min(n, vectors.shape[0])
    items = np.zeros((len(index), n), np.int64)
    scores = np.zeros((len(index), n), np.float32)
    for start in range(0, len(index), chunk):
        part = index[start : start + chunk]
        rows = es.rows[part]
        s = model.users(es.data, rows) @ vectors.T
        mask_scores(s, available, es.data.ts[rows], [es.history(int(i)) for i in part])
        top = torch.topk(s, n, dim=1)
        items[start : start + len(part)] = top.indices.cpu().numpy()
        scores[start : start + len(part)] = top.values.cpu().numpy()
    return items, scores


def exact_recommender(model: twotower.TwoTower, data: Data, chunk: int = 512) -> Recommender:
    """Exact top-K by dot product over every item, scored in chunks of `chunk` events on the model's device. The same
    list protocol.evaluate() builds the ranks from, so the protocol (history removal, availability, backfill) is the
    shared code, not a copy."""
    import torch

    model.eval()
    with torch.no_grad():
        vectors = model.all_items()
        available = torch.from_numpy(data.available_at).to(vectors.device)

        def recommend(es: EvalSet, index: Ints) -> Sequence[Ints]:
            return list(top_items(model, vectors, available, es, index, K, chunk)[0])

        return recommend


def save_serving_files(model: twotower.TwoTower, full: EvalSet, cfg: twotower.Config, out: Path, seed: int) -> None:
    """Weights, item vectors (float16), 2,000 user vectors for the ANN benchmark, and which items it may index."""
    import torch

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": cfg.to_json(), "state": state}, out / f"twotower_s{seed}.pt")
    if seed != 0:
        return
    with torch.no_grad():
        np.save(out / "item_vectors.npy", model.all_items().cpu().numpy().astype(np.float16))
        sample = full.subset(2000)
        np.save(out / "queries.npy", model.users(full.data, sample.rows).cpu().numpy())
    np.save(out / "available_before_cutoff.npy", full.data.available_at < full.cutoff)


def run_twotower(
    data: Data,
    text: Floats32,
    out: Path,
    cfg: twotower.Config,
    *,
    epochs: int,
    seeds: int = 1,
    device: str = "cpu",
    max_train_hours: float | None = None,
    base: bool = False,
    ranker_days: int = RANKER_DAYS,
    baselines: dict[str, pl.DataFrame] | None = None,
    resamples: int = 10_000,
    eval_chunk: int = 512,
    meta: dict[str, Any] | None = None,
) -> None:
    import torch

    from nextplay.baselines import SLICES
    from nextplay.eval.report import compare, ranks_table, slice_values, summarize, write_ranks

    out.mkdir(parents=True, exist_ok=True)
    meta = meta or {}
    full = eval_set(data, 1)
    backfill = popularity_order(data, full.cutoff)
    ranks: list[pl.DataFrame] = []
    coverage: list[float] = []
    runs: list[dict[str, Any]] = []
    for seed in range(seeds):
        run_cfg = replace(cfg, seed=seed, name="twotower")
        model, stats = train_scale(
            run_cfg, data, text, full.cutoff, device, epochs, max_train_hours and max_train_hours * 3600
        )
        started = time.time()
        scores = evaluate(exact_recommender(model, data, eval_chunk), full, backfill)
        stats["eval_seconds"] = time.time() - started
        ranks.append(ranks_table(full, scores))
        coverage.append(scores.coverage_at_10)
        runs.append(stats)
        write_ranks(out / f"ranks_twotower_s{seed}.parquet", ranks[-1])
        save_serving_files(model, full, run_cfg, out, seed)
        del model
        if base:  # the retriever the ranker's training events are scored with: nothing at or after cutoff - 183 days
            base_cfg = replace(run_cfg, name="base")
            early = full.cutoff - ranker_days * DAY_MS
            model, stats = train_scale(
                base_cfg, data, text, early, device, epochs, max_train_hours and max_train_hours * 3600
            )
            torch.save(
                {"config": base_cfg.to_json(), "state": {k: v.cpu() for k, v in model.state_dict().items()}},
                out / f"twotower_base_s{seed}.pt",
            )
            runs[-1]["base_train"] = stats
            del model
    per_seed = [float(slice_values(r, **SLICES)["all"][1][:, 0].mean()) for r in ranks]  # NDCG@10 is column 0
    train_seconds = sum(r["train_seconds"] + r.get("base_train", {}).get("train_seconds", 0.0) for r in runs)
    summary = {
        "system": "twotower",
        "window": 1,
        "config": replace(cfg, seed=0, name="twotower").to_json(),
        "seeds": list(range(seeds)),
        "n_seeds": seeds,
        "seed_std_ndcg@10": float(np.std(per_seed, ddof=1)) if seeds > 1 else None,
        "coverage@10": float(np.mean(coverage)),
        "slices": summarize(ranks, resamples=resamples, **SLICES),
        "tuning": [],
        "tuning_note": "none: settings fixed from Video_Games; epochs fixed, no early stopping on Electronics",
        "scale": {
            "items": data.n_items,
            "events": len(data.item),
            "eval_events": len(full.rows),
            "eval_protocol": "exact scores over all items, shared protocol.evaluate",
            "epochs": epochs,
            "gpu_hours_training": train_seconds / 3600,
            "gpu_hours_total": (train_seconds + sum(r["eval_seconds"] for r in runs)) / 3600,
            "runs": runs,
        },
    } | meta
    (out / "summary_twotower.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if baselines:
        diffs = {
            f"twotower - {name}": compare(ranks, other, resamples=resamples, **SLICES)
            for name, other in baselines.items()
        }
        (out / "differences_twotower.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


def load_model(path: Path, text: Floats32, device: str) -> twotower.TwoTower:
    import torch

    from nextplay.models import twotower

    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = make_model(twotower.Config(**saved["config"]), saved["state"]["ids"].numpy(), text, device)
    model.load_state_dict(saved["state"])
    ready: twotower.TwoTower = model.eval()
    return ready


# ----------------------------------------------------------------------------------------------------------------
# 4. ANN benchmark (faiss; never imports torch)
# ----------------------------------------------------------------------------------------------------------------


def recall_at_k(found: NDArray[np.int64], truth: NDArray[np.int64]) -> float:
    """Mean over queries of |found ∩ truth| / k. Padding (-1, which faiss returns when it finds fewer) never counts."""
    k = truth.shape[1]
    hits = [len(np.intersect1d(f[f >= 0], t)) for f, t in zip(found, truth, strict=True)]
    return float(np.mean(hits) / k)


def ann_benchmark(items: Floats32, queries: Floats32, k: int = 100, hnsw_m: int = 32) -> dict[str, Any]:
    """Recall@k against exact search, single-thread per-query latency, build time and index memory. Builds use every
    core; searches use one thread and one query at a time, as a serving process would."""
    import faiss as _faiss

    faiss: Any = _faiss
    threads = os.cpu_count() or 4
    n, d = items.shape
    k = min(k, n)
    ip = faiss.METRIC_INNER_PRODUCT
    faiss.omp_set_num_threads(threads)
    exact = faiss.IndexFlatIP(d)
    exact.add(items)
    truth = exact.search(queries, k)[1]
    nlist = max(1, min(4096, n // 40))

    def hnsw() -> Any:
        index = faiss.IndexHNSWFlat(d, hnsw_m, ip)
        index.hnsw.efConstruction = 200
        index.add(items)
        return index

    def ivfpq(m: int) -> Callable[[], Any]:
        def build() -> Any:
            index = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, m, 8, ip)
            index.train(items)
            index.add(items)
            return index

        return build

    families: list[tuple[str, Callable[[], Any], str, list[int]]] = [
        ("flat", lambda: exact, "", [0]),
        (f"hnsw{hnsw_m}", hnsw, "efSearch", [128, 192, 256, 384, 512]),
    ]
    if n >= 10_000:  # too few points to train PQ codebooks otherwise
        families += [(f"ivf_pq{m}", ivfpq(m), "nprobe", [4, 16, 64, 128]) for m in (16, 32) if d % m == 0]
    points = []
    for name, build, knob, values in families:
        started = time.time()
        index = build()
        built = time.time() - started
        megabytes = len(faiss.serialize_index(index)) / 1e6
        faiss.omp_set_num_threads(1)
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
            point = {
                "index": name,
                knob or "setting": value,
                f"recall@{k}": recall_at_k(np.array(found), truth),
                "p50_ms": float(np.percentile(times, 50)),
                "p95_ms": float(np.percentile(times, 95)),
                "build_s": round(built, 1),
                "megabytes": round(megabytes, 1),
            }
            points.append(point)
            print(point, flush=True)
        faiss.omp_set_num_threads(threads)
    return {
        "items": n,
        "dim": d,
        "queries": len(queries),
        "k": k,
        "nlist": nlist,
        "build_threads": threads,
        "search_threads": 1,
        "points": points,
    }


def run_ann(folder: Path, out: Path, queries: int | None = None) -> None:
    """Index the item vectors available at the validation cutoff, as retrieval.py does."""
    items = np.load(folder / "item_vectors.npy").astype(np.float32)
    keep = np.load(folder / "available_before_cutoff.npy")
    q = np.load(folder / "queries.npy").astype(np.float32)
    report = ann_benchmark(np.ascontiguousarray(items[keep]), np.ascontiguousarray(q[:queries]))
    report["code_commit"] = os.environ.get("NEXTPLAY_COMMIT", "local")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ann.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------
# 5. Ranker at scale
# ----------------------------------------------------------------------------------------------------------------


def sample_events(data: Data, cutoff: int, days: int, limit: int | None, seed: int) -> EvalSet:
    """The ranker's training events: events with a history in the `days` before the cutoff, a seeded sample of
    `limit` of them (all when None), as a window of their own (number 0) like ranking.ranker_events."""
    from nextplay import ranking

    es = ranking.ranker_events(data, cutoff, days)
    return es.subset(limit, seed) if limit else es


def chunks(n: int, size: int) -> list[tuple[int, int]]:
    return [(s, min(s + size, n)) for s in range(0, n, size)]


def featurise_chunk(
    model: twotower.TwoTower,
    vectors: Tensor,
    available: Tensor,
    table: Any,
    es: EvalSet,
    n: int,
    retrieve_chunk: int,
) -> ranking.Featurised:
    from nextplay import features, ranking

    candidates, scores = top_items(model, vectors, available, es, np.arange(len(es.rows)), n, retrieve_chunk)
    c32 = candidates.astype(np.int32)
    return ranking.Featurised(es, c32, features.build(es, table, c32, scores))


def featurise_all(
    model: twotower.TwoTower,
    table: Any,
    es: EvalSet,
    n: int,
    retrieve_chunk: int,
    block: int,
    consume: Callable[[ranking.Featurised], None],
) -> None:
    """Candidates and features for `es` in blocks of `block` events: each block goes to `consume`, then is dropped.
    Peak memory is one block of features (block x n x 16 floats), not the whole window."""
    import torch

    model.eval()
    with torch.no_grad():
        vectors = model.all_items()
        available = torch.from_numpy(es.data.available_at).to(vectors.device)
        for a, b in chunks(len(es.rows), block):
            part = EvalSet(es.data, es.window, es.rows[a:b])
            consume(featurise_chunk(model, vectors, available, table, part, n, retrieve_chunk))
            print(f"featurised {b:,}/{len(es.rows):,}", flush=True)


def chunk_ranks(part: ranking.Featurised, logits: Floats32, backfill: Ints, shown: NDArray[np.bool_]) -> pl.DataFrame:
    """ranking.final_ranks for one block; the items shown in any top 10 accumulate in `shown` across blocks."""
    from nextplay.eval.report import ranks_table

    es, data = part.es, part.es.data
    ordered = np.take_along_axis(part.candidates, np.argsort(-logits, axis=1, kind="stable"), axis=1).astype(np.int64)
    rank = np.full(len(es.rows), -1, dtype=np.int64)
    for i, row in enumerate(es.rows):
        top = finalize(ordered[i], es.history(i), int(data.ts[row]), data.available_at, backfill)
        shown[top[:10]] = True
        hit = np.flatnonzero(top == data.item[row])
        if len(hit):
            rank[i] = hit[0]
    return ranks_table(es, Scores(rank, 0.0))


def run_ranker(
    data: Data,
    items: pl.DataFrame,
    text: Floats32,
    out: Path,
    retrieval: Path,
    ranker_cfg: dcn.Config,
    *,
    seed: int = 0,
    ranker_days: int = RANKER_DAYS,
    train_events: int | None = 300_000,
    n_candidates: int = 200,
    device: str = "cpu",
    block: int = 20_000,
    retrieve_chunk: int = 256,
    baselines: dict[str, pl.DataFrame] | None = None,
    resamples: int = 10_000,
    meta: dict[str, Any] | None = None,
) -> None:
    """Two-stage protocol of ranking.py at scale. Needs twotower_s{seed}.pt (retriever fitted before the cutoff) and
    twotower_base_s{seed}.pt (fitted before cutoff - 183 days) from the twotower step."""
    import torch

    from nextplay import features, ranking
    from nextplay.baselines import SLICES
    from nextplay.eval.report import compare, summarize, write_ranks
    from nextplay.models import dcn

    out.mkdir(parents=True, exist_ok=True)
    meta = meta or {}
    full = eval_set(data, 1)
    cutoff = full.cutoff
    backfill = popularity_order(data, cutoff)
    earlier = sample_events(data, cutoff, ranker_days, train_events, seed)

    # ranker training data: candidates and features from the older retriever and older item statistics
    parts: list[ranking.Featurised] = []
    base_table = features.item_table(data, items, text, cutoff - ranker_days * DAY_MS)
    base = load_model(retrieval / f"twotower_base_s{seed}.pt", text, device)
    featurise_all(base, base_table, earlier, n_candidates, retrieve_chunk, block, parts.append)
    del base, base_table
    learn = ranking.Featurised(
        earlier,
        np.concatenate([p.candidates for p in parts]),
        np.concatenate([p.x for p in parts]),
    )
    del parts
    group = learn.es.users % 10  # users, not events, split as in ranking.py: 80% fit, 10% stop, 10% calibrate
    fit_on, stop = learn.take(group >= 2), learn.take(group == 0)
    model, log = dcn.train(replace(ranker_cfg, seed=seed), fit_on.x, fit_on.labels, stop.x, stop.labels)
    torch.save({"config": model.cfg.to_json(), "state": model.state_dict()}, out / f"dcn_s{seed}.pt")
    del learn, fit_on, stop

    # the validation window, in blocks, with the newer retriever and item statistics
    table = features.item_table(data, items, text, cutoff)
    retriever = load_model(retrieval / f"twotower_s{seed}.pt", text, device)
    names = ("two_stage", "retrieval_only")
    tables: dict[str, list[pl.DataFrame]] = {name: [] for name in names}
    shown = {name: np.zeros(data.n_items, bool) for name in names}
    found = [0, 0]
    log_rank = features.NAMES.index("log_rank")

    def consume(part: ranking.Featurised) -> None:
        logits = dcn.predict(model, part.x)
        tables["two_stage"].append(chunk_ranks(part, logits, backfill, shown["two_stage"]))
        tables["retrieval_only"].append(chunk_ranks(part, -part.x[..., log_rank], backfill, shown["retrieval_only"]))
        found[0] += int(part.labels.any(axis=1).sum())
        found[1] += len(part.es.rows)

    featurise_all(retriever, table, full, n_candidates, retrieve_chunk, block, consume)
    catalogue = int((data.available_at < data.bounds[1][1]).sum())
    ranks = {name: pl.concat(t) for name, t in tables.items()}
    for name, frame in ranks.items():
        assert frame.height == len(full.rows)
        write_ranks(out / f"ranks_{name}_s{seed}.parquet", frame)
        summary = {
            "system": name,
            "window": 1,
            "config": {
                "retriever": chosen_config().to_json(),
                "ranker": model.cfg.to_json(),
                "candidates": n_candidates,
            },
            "seeds": [seed],
            "n_seeds": 1,
            "ranker_days": ranker_days,
            "ranker_events": len(earlier.rows),
            "ranker_events_sampled": bool(train_events),
            "coverage@10": float(shown[name].sum()) / max(catalogue, 1),
            "target_in_candidates": found[0] / max(found[1], 1),
            "ranker_training": log,
            "slices": summarize(frame, resamples=resamples, **SLICES),
        } | meta
        (out / f"summary_{name}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    compared = {"retrieval_only": ranks["retrieval_only"]} | (baselines or {})
    diffs = {
        f"two_stage - {name}": compare(ranks["two_stage"], other, resamples=resamples, **SLICES)
        for name, other in compared.items()
    }
    (out / "differences_two_stage.json").write_text(json.dumps(diffs, indent=1) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------------


def find(given: Path | None, pattern: str) -> Path:
    return given or next(Path("/kaggle/input").rglob(pattern))


def load_baselines(folder: Path | None) -> dict[str, pl.DataFrame]:
    try:
        found = folder or next(Path("/kaggle/input").rglob("ranks_popularity.parquet")).parent
    except StopIteration:
        return {}
    return {p.stem.removeprefix("ranks_"): pl.read_parquet(p) for p in sorted(found.glob("ranks_*.parquet"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
        p.add_argument("--text", type=Path, help="item_text.npy (found if omitted)")
        p.add_argument("--baselines", type=Path, help="folder with baseline ranks (found if omitted)")
        p.add_argument("--resamples", type=int, default=10_000)

    e = sub.add_parser("embed", help="bge-small vectors on every GPU")
    e.add_argument("--data", type=Path)
    e.add_argument("--batch", type=int, default=256)
    t = sub.add_parser("twotower", help="train on a GPU, exact evaluation")
    common(t)
    t.add_argument("--epochs", type=int, default=5, help="fixed; no early stopping or tuning on Electronics")
    t.add_argument("--seeds", type=int, default=1, help="number of seeds (0..n-1)")
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--lr", type=float, default=2e-3, help="Video_Games 1e-3 at batch 1024, scaled with sqrt(batch)")
    t.add_argument("--vg-summary", type=Path, help="summary_twotower.json of Video_Games (else the recorded values)")
    t.add_argument("--max-train-hours", type=float, default=1.5, help="per model; stops training and says so")
    t.add_argument("--base", action="store_true", help="also train the older retriever the ranker needs")
    t.add_argument("--eval-chunk", type=int, default=512)
    a = sub.add_parser("ann", help="Flat / HNSW / IVF-PQ benchmark")
    a.add_argument("--vectors", type=Path, help="folder with item_vectors.npy, queries.npy (found if omitted)")
    a.add_argument("--queries", type=int, default=1000)
    r = sub.add_parser("ranker", help="two-stage ranker on sampled training events")
    common(r)
    r.add_argument("--retrieval", type=Path, help="folder with twotower_s0.pt and twotower_base_s0.pt")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--train-events", type=int, default=300_000)
    r.add_argument("--candidates", type=int, default=200)
    r.add_argument("--block", type=int, default=20_000, help="events featurised and scored at a time")
    r.add_argument("--retrieve-chunk", type=int, default=256)
    r.add_argument("--cross", type=int, default=CHOSEN_RANKER["cross"])
    r.add_argument("--hidden", type=int, nargs="+", default=list(CHOSEN_RANKER["hidden"]))
    args = ap.parse_args()

    if args.command == "ann":  # no torch in this process
        run_ann(
            find(args.vectors, "item_vectors.npy").parent if not args.vectors else args.vectors, args.out, args.queries
        )
        return
    folder = args.data or find(None, "items.parquet").parent
    if args.command == "embed":
        run_embed(folder, args.out, args.batch)
        return

    import torch

    from nextplay.models import dcn

    torch.set_num_threads(os.cpu_count() or 4)
    device = visible_devices()[0]  # the first CUDA GPU; else NEXTPLAY_DEVICE (mps) or the CPU
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    text = np.load(find(args.text, "item_text.npy")).astype(np.float32)
    meta = {"code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"), "torch": torch.__version__}
    data = load_data(folder, split)
    baselines = load_baselines(args.baselines)
    if args.command == "twotower":
        cfg = chosen_config(args.vg_summary, batch=args.batch, lr=args.lr, uniform_negatives=args.batch)
        run_twotower(
            data,
            text,
            args.out,
            cfg,
            epochs=args.epochs,
            seeds=args.seeds,
            device=device,
            max_train_hours=args.max_train_hours,
            base=args.base,
            baselines=baselines,
            resamples=args.resamples,
            eval_chunk=args.eval_chunk,
            meta=meta,
        )
    else:
        retrieval = args.retrieval or find(None, "twotower_s0.pt").parent
        run_ranker(
            data,
            pl.read_parquet(folder / "items.parquet"),
            text,
            args.out,
            retrieval,
            dcn.Config(cross=args.cross, hidden=tuple(args.hidden)),
            seed=args.seed,
            train_events=args.train_events,
            n_candidates=args.candidates,
            device=device,
            block=args.block,
            retrieve_chunk=args.retrieve_chunk,
            baselines=baselines,
            resamples=args.resamples,
            meta=meta,
        )


if __name__ == "__main__":
    main()
