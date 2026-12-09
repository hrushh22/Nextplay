"""Build the in-browser demo bundle (site/demo/) from trained objects, or a synthetic one.

    python scripts/export_demo.py --synthetic --out site/demo          # random weights, made-up titles
    python scripts/export_demo.py --artifacts artifacts/video_games --out site/demo   # real (Kaggle job, see STEPS)

The bundle holds only item ids, titles and values derived from the models. No review text, ratings, user ids,
histories or images go in. Format 1, every array little-endian, row-major:

    manifest.json   sizes, feature names and groups, calibrator, file table, the list of approximations
    items.json      {"ids": [...], "titles": [...]}, most popular item first; index = position in this list
    vectors.f16     (items, dim)     two-tower item vectors (unit rows), used for retrieval and "nearest history item"
    hist.f16        (items, hidden)  the user tower's per-item input (ID embedding + projected text), precomputed
    stats.f16       (items, 4)       log1p count, log1p count in 30 days, log1p count in 7 days, log1p age in days
    text.f16        (items, text_dim) unit rows of the item text embedding (PCA-reduced if the original is wider)
    codes.i32       (items, 2)       store code, category code (-1 = none)
    covis_idx.u16   (items, K)       the K most similar items by co-visitation, as indices into this list
    covis_val.f16   (items, K)       their similarity weights (0 = padding)
    tower.onnx      hist rows of one user, oldest first (n, hidden) -> query vector (1, dim); n <= history
    ranker.onnx     features (candidates, len(feature_names)) -> logits (candidates,)

The browser does the lookups and the feature joins; the two graphs hold no big embedding tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy import sparse
from torch import Tensor, nn

from nextplay import features
from nextplay.models import dcn, twotower

FORMAT = 1
DAY_MS = 86_400_000
MAX_BYTES = 15_000_000
CANDIDATES = 200
STATS = ("log_count", "log_count_30d", "log_count_7d", "log_age_days")
Floats = NDArray[np.float32]
Ints = NDArray[np.int64]


class HistoryGraph(nn.Module):  # type: ignore[misc,unused-ignore]
    """`TwoTower.user_vectors` for one user whose items are already looked up as rows of `hist.f16`."""

    def __init__(self, tower: twotower.TwoTower) -> None:
        super().__init__()
        self.tower = tower

    def forward(self, x: Tensor) -> Tensor:
        t = self.tower
        # positions n-1 .. 0 built from the input so the exported graph keeps a dynamic history length
        position = torch.flip(torch.cumsum(torch.ones_like(x[:, 0]), dim=0) - 1, [0]).long()
        h = x + t.position(position)
        w = torch.softmax(t.attention(h).squeeze(1), dim=0)
        pooled = (h * w.unsqueeze(1)).sum(dim=0, keepdim=True)
        return F.normalize(t.user_mlp(torch.cat([pooled, h[-1:]], dim=1)), dim=1)


def pca_reduce(text: Floats, dim: int) -> Floats:
    """Project onto the top `dim` right singular vectors (no centring, so dot products are kept as well as possible)
    and renormalise the rows."""
    if text.shape[1] <= dim:
        return text
    _, _, vt = np.linalg.svd(text, full_matrices=False)
    reduced = text @ vt[:dim].T
    unit: Floats = (reduced / np.maximum(np.linalg.norm(reduced, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    return unit


def truncate_covisitation(similar: sparse.csr_matrix, choose: Ints, k: int) -> tuple[NDArray[np.uint16], Floats]:
    """The `k` largest entries of each chosen item's row, restricted to chosen items, as (indices, weights)."""
    sub = similar[choose][:, choose].tocsr()
    idx = np.zeros((len(choose), k), np.uint16)
    val = np.zeros((len(choose), k), np.float32)
    for r in range(len(choose)):
        lo, hi = sub.indptr[r], sub.indptr[r + 1]
        cols, weights = sub.indices[lo:hi], sub.data[lo:hi]
        best = np.argsort(-weights, kind="stable")[:k]
        idx[r, : len(best)] = cols[best]
        val[r, : len(best)] = weights[best]
    return idx, val


def thin(x: NDArray[np.float64], y: NDArray[np.float64], points: int = 256) -> tuple[list[float], list[float]]:
    keep = np.unique(np.linspace(0, len(x) - 1, min(points, len(x))).astype(int))
    return [float(v) for v in x[keep]], [float(v) for v in y[keep]]


def build_bundle(
    out: Path,
    tower: twotower.TwoTower,
    ranker: dcn.DCNv2,
    calibrator: dcn.Calibrator,
    table: features.ItemTable,
    titles: list[str],
    *,
    size: int = 20_000,
    text_dim: int = 64,
    neighbours: int = 20,
    now_ms: int,
    synthetic: bool,
    item_ids: Ints | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Write the bundle for the `size` most popular items. Returns the manifest."""
    n = len(table.count)
    assert len(titles) == n, f"{len(titles)} titles for {n} items"
    size = min(size, n)
    assert size <= 65_535, "covis_idx is uint16"
    choose = np.argsort(-table.count, kind="stable")[:size].astype(np.int64)
    ids = choose if item_ids is None else item_ids[choose]
    tower.eval()
    ranker.eval()
    with torch.no_grad():
        vectors = tower.item_vectors(tower.item_input(torch.from_numpy(choose), False)).numpy()
        hist = tower.item_input(torch.from_numpy(choose), False).numpy()
    text = pca_reduce(table.text[choose], text_dim)
    age = np.log1p(np.maximum(now_ms - table.available_at[choose], 0) / DAY_MS)
    stats = np.stack(
        [np.log1p(table.count[choose]), np.log1p(table.count_30d[choose]), np.log1p(table.count_7d[choose]), age],
        axis=1,
    )
    codes = np.stack([table.store[choose], table.category[choose]], axis=1).astype(np.int32)
    covis_idx, covis_val = truncate_covisitation(table.similar, choose, neighbours)

    out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, NDArray[Any]] = {
        "vectors.f16": vectors.astype("<f2"),
        "hist.f16": hist.astype("<f2"),
        "stats.f16": stats.astype("<f2"),
        "text.f16": text.astype("<f2"),
        "codes.i32": codes.astype("<i4"),
        "covis_idx.u16": covis_idx.astype("<u2"),
        "covis_val.f16": covis_val.astype("<f2"),
    }
    files: dict[str, dict[str, Any]] = {}
    for name, array in arrays.items():
        (out / name).write_bytes(np.ascontiguousarray(array).tobytes())
        files[name] = {"dtype": str(array.dtype.str), "shape": list(array.shape)}
    short = [" ".join(t.split())[:90] for t in (titles[i] for i in choose)]
    (out / "items.json").write_text(
        json.dumps({"ids": [int(i) for i in ids], "titles": short}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    export_graphs(tower, ranker, out)
    cal_x, cal_y = thin(calibrator.x, calibrator.y)
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "synthetic": synthetic,
        "label": label
        or ("SYNTHETIC: random weights and made-up titles; the recommendations mean nothing." if synthetic else ""),
        "items": size,
        "dim": int(vectors.shape[1]),
        "hidden": int(hist.shape[1]),
        "history": int(tower.cfg.history),
        "text_dim": int(text.shape[1]),
        "neighbours": neighbours,
        "candidates": CANDIDATES,
        "now_ms": int(now_ms),
        "feature_names": list(features.NAMES),
        "groups": {g: list(names) for g, names in features.GROUPS.items()},
        "stats": list(STATS),
        "calibrator": {"x": cal_x, "y": cal_y},
        "files": files,
        "approximations": approximations(table, size, n, text_dim, neighbours),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def approximations(table: features.ItemTable, size: int, n: int, text_dim: int, neighbours: int) -> list[str]:
    found = [
        f"Only the {size} most popular of {n} items are in the demo; retrieval searches only these.",
        "The time since the user's last event is fixed at zero and item ages are measured at the bundle's date.",
        "Vectors and per-item inputs are stored as float16.",
        f"Co-visitation uses each item's {neighbours} strongest neighbours inside the demo list.",
    ]
    if table.text.shape[1] > text_dim:
        found.append(
            f"Text-similarity features use a {text_dim}-dimension PCA of the {table.text.shape[1]}-dimension text "
            "embedding, so they differ slightly from the trained ranker's inputs."
        )
    return found


def export_graphs(tower: twotower.TwoTower, ranker: dcn.DCNv2, out: Path) -> None:
    hidden = tower.cfg.hidden
    width = len(ranker.mean)
    with torch.no_grad():
        torch.onnx.export(
            HistoryGraph(tower).eval(),
            (torch.zeros(3, hidden),),
            str(out / "tower.onnx"),
            input_names=["x"],
            output_names=["query"],
            dynamic_axes={"x": {0: "history"}},
            opset_version=17,
            dynamo=False,
        )
        torch.onnx.export(
            ranker,
            (torch.zeros(4, width),),
            str(out / "ranker.onnx"),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "candidates"}},
            opset_version=17,
            dynamo=False,
        )


def total_bytes(out: Path) -> int:
    return sum(p.stat().st_size for p in out.iterdir() if p.is_file())


# ---------------------------------------------------------------- reading a bundle and a reference recommender


def load_bundle(directory: Path) -> dict[str, Any]:
    """The manifest, the items and every array as float32 / int arrays (the reference for the browser code)."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    bundle: dict[str, Any] = {"manifest": manifest, "dir": directory}
    bundle["items"] = json.loads((directory / "items.json").read_text(encoding="utf-8"))
    for name, spec in manifest["files"].items():
        raw = np.frombuffer((directory / name).read_bytes(), dtype=np.dtype(spec["dtype"]))
        array = raw.reshape(spec["shape"])
        bundle[name.split(".")[0]] = array.astype(np.float32) if array.dtype.kind == "f" else array.astype(np.int64)
    return bundle


def feature_block(bundle: dict[str, Any], history: Ints, query: Floats) -> tuple[Ints, Floats]:
    """Candidates (indices, best first) and their ranker inputs for one history; mirrors site/js/recommender.js."""
    m = bundle["manifest"]
    names: list[str] = m["feature_names"]
    col = {name: i for i, name in enumerate(names)}
    scores = bundle["vectors"] @ query
    scores[history] = -np.inf
    n = min(m["candidates"], m["items"] - len(history))
    items = np.argsort(-scores, kind="stable")[:n].astype(np.int64)
    x = np.zeros((n, len(names)), np.float32)
    x[:, col["score"]] = scores[items]
    x[:, col["log_rank"]] = np.log1p(np.arange(n, dtype=np.float32))
    stats = bundle["stats"][items]
    for j, name in enumerate(STATS):
        x[:, col[name]] = stats[:, j]
    x[:, col["unseen"]] = stats[:, 0] == 0
    recent = history[-20:]
    text = bundle["text"]
    mean = text[recent].mean(axis=0)
    mean /= max(float(np.linalg.norm(mean)), 1e-12)
    x[:, col["text_newest"]] = text[items] @ text[history[-1]]
    x[:, col["text_history"]] = text[items] @ mean
    store, category = bundle["codes"][:, 0], bundle["codes"][:, 1]
    x[:, col["store_newest"]] = (store[items] == store[history[-1]]) & (store[items] >= 0)
    x[:, col["store_share"]] = ((store[items][:, None] == store[recent][None, :]) & (store[items][:, None] >= 0)).mean(
        axis=1
    )
    x[:, col["category_newest"]] = (category[items] == category[history[-1]]) & (category[items] >= 0)
    x[:, col["log_history"]] = np.log1p(len(history))
    x[:, col["log_days_since"]] = 0.0
    last = history[-5:]
    weights = 0.8 ** np.arange(len(last) - 1, -1, -1)
    newest = (np.arange(len(last)) == len(last) - 1).astype(np.float64)
    for name, w in (("covis_recent", weights), ("covis_newest", newest)):
        acc = np.zeros(m["items"], np.float32)
        for item, weight in zip(last, w, strict=True):
            np.add.at(acc, bundle["covis_idx"][item], weight * bundle["covis_val"][item])
        x[:, col[name]] = acc[items]
    return items, x


def reference_recommend(bundle: dict[str, Any], history: list[int], k: int = 10) -> list[dict[str, Any]]:
    """The whole demo pipeline with onnxruntime: tower graph, retrieval, features, ranker graph, calibration."""
    import onnxruntime as ort

    d = bundle["dir"]
    tower = ort.InferenceSession(str(d / "tower.onnx"), providers=["CPUExecutionProvider"])
    ranker = ort.InferenceSession(str(d / "ranker.onnx"), providers=["CPUExecutionProvider"])
    past = np.asarray(history, dtype=np.int64)
    query = tower.run(None, {"x": bundle["hist"][past[-bundle["manifest"]["history"] :]]})[0][0]
    items, x = feature_block(bundle, past, query)
    logits = ranker.run(None, {"features": x})[0]
    order = np.argsort(-logits, kind="stable")[:k]
    cal = bundle["manifest"]["calibrator"]
    prob = np.interp(1 / (1 + np.exp(-logits[order].astype(np.float64))), cal["x"], cal["y"])
    return [
        {"item": int(items[i]), "retrieval_rank": int(i), "logit": float(logits[i]), "probability": float(p)}
        for i, p in zip(order, prob, strict=True)
    ]


# ---------------------------------------------------------------- synthetic objects

GENRES = ["Quest", "Racer", "Tactics", "Puzzle", "Arena", "Farm", "Voyage", "Siege"]
ADJECTIVES = ["Iron", "Silent", "Golden", "Hollow", "Neon", "Crimson", "Lunar", "Wild", "Paper", "Rusty"]
NOUNS = ["Fox", "Harbor", "Engine", "Garden", "Comet", "Citadel", "Lantern", "Marsh", "Orbit", "Vale"]


def synthetic_objects(
    n: int = 3000, text_dim: int = 32, neighbours: int = 20, seed: int = 0
) -> tuple[twotower.TwoTower, dcn.DCNv2, dcn.Calibrator, features.ItemTable, list[str]]:
    """Random weights and statistics with the real shapes, and made-up titles. Item text vectors cluster by genre."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    genre = rng.integers(0, len(GENRES), n)
    centres = rng.normal(size=(len(GENRES), text_dim))
    text = (centres[genre] * 2.0 + rng.normal(size=(n, text_dim))).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    cfg = twotower.Config(dim=64)
    tower = twotower.TwoTower(cfg, np.arange(1, n + 1, dtype=np.int64), text)
    width = len(features.NAMES)
    ranker = dcn.DCNv2(dcn.Config(), torch.zeros(width), torch.ones(width))
    popularity = np.minimum(rng.zipf(1.4, n), 50_000).astype(np.float32)
    rows = np.repeat(np.arange(n), neighbours)
    same = np.array([rng.choice(np.flatnonzero(genre == g), neighbours) for g in genre])
    similar = sparse.csr_matrix((rng.random(n * neighbours).astype(np.float32), (rows, same.ravel())), shape=(n, n))
    now = 1_700_000_000_000
    table = features.ItemTable(
        count=popularity,
        count_30d=np.floor(popularity * 0.1).astype(np.float32),
        count_7d=np.floor(popularity * 0.03).astype(np.float32),
        available_at=(now - rng.integers(30, 3000, n) * DAY_MS).astype(np.int64),
        store=genre.astype(np.int64),
        category=(genre * 3 + rng.integers(0, 3, n)).astype(np.int64),
        text=text,
        similar=similar,
    )
    titles = [
        f"{ADJECTIVES[rng.integers(0, 10)]} {NOUNS[rng.integers(0, 10)]} {GENRES[g]} {i:04d}"
        for i, g in enumerate(genre)
    ]
    identity = dcn.Calibrator(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    return tower, ranker, identity, table, titles


def from_artifacts(directory: Path) -> tuple[Any, ...]:
    """Trained objects from a directory with tower.pt, ranker.pt, calibrator.npz, items.npz, similar.npz and
    titles.tsv, as written by nextplay.serving.export (the layout `serving.artifacts.save` uses)."""
    from nextplay.serving import catalog, engine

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
    tower = twotower.TwoTower(twotower.Config(**tower_file["config"]), tower_file["state"]["ids"].numpy(), table.text)
    tower.load_state_dict(tower_file["state"], strict=False)
    cfg = dcn.Config(**{**ranker_file["config"], "hidden": tuple(ranker_file["config"]["hidden"])})
    state = ranker_file["state"]
    ranker = dcn.DCNv2(cfg, state["mean"], state["std"])
    ranker.load_state_dict(state)
    titles = [t for _, t in sorted(catalog.read_titles(directory / catalog.TITLES_FILE))]
    return tower, ranker, engine.load_calibrator(directory / "calibrator.npz"), table, titles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("site/demo"))
    ap.add_argument("--synthetic", action="store_true", help="random weights and made-up titles, labelled as such")
    ap.add_argument("--artifacts", type=Path, help="a trained run's artifact folder (without --synthetic)")
    ap.add_argument("--size", type=int, default=None, help="items in the bundle (default 20000; 3000 if synthetic)")
    ap.add_argument("--now", type=int, default=None, help="reference time in ms for item ages (default: latest item)")
    args = ap.parse_args()
    if args.synthetic:
        size = args.size or 3000
        tower, ranker, calibrator, table, titles = synthetic_objects(max(size, 3000))
        now = args.now or 1_700_000_000_000
    elif args.artifacts is not None:
        size = args.size or 20_000
        tower, ranker, calibrator, table, titles = from_artifacts(args.artifacts)
        now = args.now or int(table.available_at.max())
    else:
        sys.exit("give --synthetic or --artifacts")
    manifest = build_bundle(
        args.out, tower, ranker, calibrator, table, titles, size=size, now_ms=now, synthetic=args.synthetic
    )
    if args.synthetic:
        examples = [{"name": f"{g} fan (made up)", "contains": g, "take": 4} for g in ("Quest", "Racer", "Puzzle")]
        (args.out / "examples.json").write_text(json.dumps({"examples": examples}, indent=1) + "\n", encoding="utf-8")
    total = total_bytes(args.out)
    print(f"{manifest['items']} items, {total / 1e6:.2f} MB in {args.out}")
    if total > MAX_BYTES:
        sys.exit(f"bundle is {total / 1e6:.1f} MB, over the {MAX_BYTES / 1e6:.0f} MB budget: lower --size")


if __name__ == "__main__":
    main()
