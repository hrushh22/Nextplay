"""Frozen text embeddings for every catalogue item with bge-small-en-v1.5 (CLS pooling, unit length).

    python -m nextplay.embed --out <folder>

Writes item_text.npy (float16, row i = item i) and embed.json. Runs on a CPU; torch and transformers are imported
only here, so the rest of the package does not need them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MAX_TOKENS = 256
Floats32 = NDArray[np.float32]


def encode_all(texts: Sequence[str], encode: Callable[[list[str]], Floats32], batch: int) -> Floats32:
    """Encode in batches of similar length (less padding), returning rows in the original order."""
    order = np.argsort([len(t) for t in texts], kind="stable")
    out: Floats32 | None = None
    started = time.time()
    for start in range(0, len(order), batch):
        index = order[start : start + batch]
        vectors = encode([texts[i] for i in index])
        if out is None:
            out = np.empty((len(texts), vectors.shape[1]), np.float32)
        out[index] = vectors
        if start // batch % 100 == 0:
            print(f"{start + len(index):,}/{len(texts):,} in {time.time() - started:.0f}s", flush=True)
    assert out is not None, "no texts"
    return out


def load_encoder() -> Callable[[list[str]], Floats32]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval()
    torch.set_num_threads(os.cpu_count() or 4)

    def encode(texts: list[str]) -> Floats32:
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        with torch.inference_mode():
            cls = model(**inputs).last_hidden_state[:, 0]
        return np.asarray(torch.nn.functional.normalize(cls, dim=1).numpy(), np.float32)

    return encode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder with items.parquet (found if omitted)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    folder = args.data or next(Path("/kaggle/input").rglob("items.parquet")).parent
    items = pl.read_parquet(folder / "items.parquet").sort("item")
    assert items["item"].to_list() == list(range(items.height)), "item ids must be 0..n-1"
    started = time.time()
    vectors = encode_all(items["text"].to_list(), load_encoder(), args.batch).astype(np.float16)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "item_text.npy", vectors)
    import torch
    import transformers

    meta = {
        "model": MODEL,
        "revision": REVISION,
        "max_tokens": MAX_TOKENS,
        "shape": list(vectors.shape),
        "sha256": hashlib.sha256((args.out / "item_text.npy").read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"),
        "seconds": round(time.time() - started),
    }
    (args.out / "embed.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
