"""SASRec (Kang and McAuley, ICDM 2018): a causal transformer over a user's item sequence, trained with full
cross-entropy over the catalogue, which is what makes it a strong baseline (Klenitskiy and Vasilev, RecSys 2023).

Sequences are right-padded: with a causal mask, a real position never attends to the padding after it.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nextplay.eval.metrics import METRICS, per_event, per_user
from nextplay.eval.protocol import Data, EvalSet, Ints, K, Recommender, evaluate

DAY_MS = 86_400_000
PAD, UNK = 0, 1  # item index 0 is padding, 1 is "not in the training catalogue"


@dataclass(frozen=True)
class Config:
    dim: int = 64
    layers: int = 2
    heads: int = 2
    length: int = 50
    dropout: float = 0.2
    train_days: int | None = None
    batch: int = 256
    max_positions: int = 4096  # per batch: each position is scored against the whole catalogue (GPU memory)
    lr: float = 1e-3
    max_epochs: int = 30
    patience: int = 3
    seed: int = 0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def vocabulary(data: Data, cutoff: int) -> tuple[Ints, Ints]:
    """(index per item, item per index). Items with no event before the cutoff are UNK."""
    seen = np.unique(data.item[data.ts < cutoff])
    index = np.full(data.n_items, UNK, np.int64)
    index[seen] = np.arange(len(seen)) + 2
    return index, np.concatenate([[-1, -1], seen])


def sequences(data: Data, cutoff: int, length: int, train_days: int | None, index: Ints) -> list[Ints]:
    """Each user's last `length + 1` training items (inputs and shifted targets), users with at least two."""
    mask = data.ts < cutoff
    if train_days is not None:
        mask &= data.ts >= cutoff - train_days * DAY_MS
    users, items = data.user[mask], index[data.item[mask]]  # already sorted by (user, ts)
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    ends = np.r_[starts[1:], len(users)]
    return [items[max(a, b - length - 1) : b] for a, b in zip(starts, ends, strict=True) if b - a >= 2]


def make_batches(lengths: Ints, order: Ints, batch: int, max_positions: int) -> list[Ints]:
    """Cut `order` (shortest first) into batches of at most `batch` sequences and about `max_positions` padded
    input positions. A single sequence longer than the budget still forms its own batch."""
    batches, start = [], 0
    for end in range(1, len(order) + 1):
        full = end - start > batch or (end - start) * (lengths[order[end - 1]] - 1) > max_positions
        if full and end - 1 > start:
            batches.append(order[start : end - 1])
            start = end - 1
    batches.append(order[start:])
    return batches


def pad(rows: Sequence[Ints]) -> Tensor:
    out = np.full((len(rows), max(len(r) for r in rows)), PAD, np.int64)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return torch.from_numpy(out)


class SASRec(nn.Module):  # type: ignore[misc,unused-ignore]
    def __init__(self, cfg: Config, n_indices: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.items = nn.Embedding(n_indices, cfg.dim, padding_idx=PAD)
        self.positions = nn.Embedding(cfg.length, cfg.dim)
        nn.init.normal_(self.items.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            cfg.dim, cfg.heads, 4 * cfg.dim, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        t = x.shape[1]
        h = self.drop(self.items(x) + self.positions(torch.arange(t, device=x.device)))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        return self.norm(self.encoder(h, mask=causal))


def loss_for(model: SASRec, batch: Tensor) -> Tensor:
    inputs, targets = batch[:, :-1], batch[:, 1:]
    h = model(inputs)
    real = targets > UNK
    logits = h[real] @ model.items.weight.T
    logits[:, : UNK + 1] = float("-inf")
    return F.cross_entropy(logits, targets[real])


def recommender(model: SASRec, index: Ints, item_of: Ints, device: str) -> Recommender:
    model.eval()

    def recommend(es: EvalSet, events: Ints) -> Sequence[Ints]:
        histories = [index[es.history(int(i))[-model.cfg.length :]] for i in events]
        x = pad(histories).to(device)
        with torch.no_grad():
            h = model(x)
            last = torch.tensor([len(r) - 1 for r in histories], device=device)
            scores = h[torch.arange(len(events), device=device), last] @ model.items.weight.T
            scores[:, : UNK + 1] = float("-inf")
            need = min(K + int(es.data.prior[es.rows[events]].max()), scores.shape[1] - 2)
            top = torch.topk(scores, need, dim=1).indices.cpu().numpy()
        return [item_of[row] for row in top]

    return recommend


def train(
    cfg: Config, data: Data, cutoff: int, monitor: EvalSet, backfill: Ints, device: str = "cpu"
) -> tuple[SASRec, list[dict[str, float]], Recommender]:
    """Early stopping on the monitor events' NDCG@10. Returns the best epoch's model and its recommender."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    index, item_of = vocabulary(data, cutoff)
    rows = sequences(data, cutoff, cfg.length, cfg.train_days, index)
    lengths = np.array([len(r) for r in rows])
    model = SASRec(cfg, len(item_of)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    log: list[dict[str, float]] = []
    best, waited = -1.0, 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(cfg.max_epochs):
        started, losses = time.time(), []
        model.train()
        # batches of similar length (less padding), in a new order every epoch
        order = np.lexsort((rng.random(len(rows)), lengths))
        batches = make_batches(lengths, order, cfg.batch, cfg.max_positions)
        for b in rng.permutation(len(batches)):
            loss = loss_for(model, pad([rows[i] for i in batches[b]]).to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        ranks = evaluate(recommender(model, index, item_of, device), monitor, backfill).rank
        ndcg = float(per_user(monitor.users, per_event(ranks))[1][:, METRICS.index("ndcg@10")].mean())
        mean_loss = float(torch.stack(losses).mean())
        entry = {"epoch": epoch, "loss": mean_loss, "ndcg@10": ndcg, "seconds": time.time() - started}
        log.append(entry)
        print(f"sasrec seed {cfg.seed}: " + ", ".join(f"{k} {v:.4g}" for k, v in entry.items()), flush=True)
        if ndcg > best:
            best, waited = ndcg, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, log, recommender(model, index, item_of, device)
