"""Two-tower retrieval trained with a sampled softmax and logQ correction.

Item tower: a learned ID vector (items with too little training data share an UNK vector) concatenated with a
projection of the frozen text embedding, then an MLP. User tower: the user's recent items, encoded by the same item
input layer plus a recency position, attention-pooled and combined with the newest item. Both towers output unit
vectors; the score is their dot product divided by a temperature.

Training: every training event with at least one earlier event is an example (history -> next item). Negatives are
the other targets in the batch plus uniformly sampled catalogue items. In-batch negatives are drawn in proportion to
popularity, so without correction the model learns to under-score popular items; subtracting log q(item), the
item's probability of being sampled as a candidate, removes that bias (Yi et al., RecSys 2019). ID dropout replaces
an item's ID with UNK at random, so the tower also learns to represent items from text alone, which is what an item
with no history gets at serving time (Volkovs et al., NeurIPS 2017).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

from nextplay.eval.metrics import METRICS, per_event, per_user
from nextplay.eval.protocol import Data, EvalSet, Ints, K, Recommender, evaluate

DAY_MS = 86_400_000


@dataclass(frozen=True)
class Config:
    name: str = "twotower"
    dim: int = 64
    hidden: int = 128
    history: int = 20
    temperature: float = 0.05
    train_days: int | None = 730
    id_min_count: int = 2
    id_dropout: float = 0.1
    text: bool = True
    logq: bool = True
    uniform_negatives: int = 1024
    batch: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-6
    max_epochs: int = 30
    patience: int = 3
    seed: int = 0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def histories(data: Data, rows: Ints, length: int) -> tuple[Ints, Ints, Ints, Ints]:
    """Packed histories of the events at `rows`: each user's last `length` items strictly before the event.

    Returns (items, segment of each item, recency position with 0 = newest, index of each segment's newest item).
    Every row must have at least one earlier event."""
    counts = np.minimum(data.prior[rows], length)
    assert (counts >= 1).all(), "every example needs a history"
    starts = data.user_start[data.user[rows]] + data.prior[rows] - counts
    ends = np.cumsum(counts)
    offsets = np.arange(ends[-1]) - np.repeat(ends - counts, counts)
    items = data.item[np.repeat(starts, counts) + offsets]
    position = np.repeat(counts, counts) - 1 - offsets
    return items, np.repeat(np.arange(len(rows)), counts), position, ends - 1


def pack(lists: Sequence[Ints], length: int) -> tuple[Ints, Ints, Ints, Ints]:
    """Like `histories`, for plain lists of items (oldest first), as used when serving."""
    tails = [np.asarray(h[-length:], dtype=np.int64) for h in lists]
    assert all(len(t) >= 1 for t in tails), "every user needs a history"
    counts = np.array([len(t) for t in tails])
    ends = np.cumsum(counts)
    return (
        np.concatenate(tails),
        np.repeat(np.arange(len(tails)), counts),
        np.concatenate([np.arange(c - 1, -1, -1) for c in counts]),
        ends - 1,
    )


def vocabulary(data: Data, cutoff: int, min_count: int) -> Ints:
    """ID index per item: 1..V for items with at least `min_count` events before the cutoff, 0 (UNK) otherwise."""
    counts = np.bincount(data.item[data.ts < cutoff], minlength=data.n_items)
    known = counts >= min_count
    ids = np.zeros(data.n_items, np.int64)
    ids[known] = np.arange(1, int(known.sum()) + 1)
    return ids


class TwoTower(nn.Module):  # type: ignore[misc,unused-ignore]
    def __init__(self, cfg: Config, ids: Ints, text: NDArray[np.float32]) -> None:
        super().__init__()
        self.cfg = cfg
        half = cfg.hidden // 2
        self.register_buffer("ids", torch.from_numpy(ids))
        frozen = torch.from_numpy(text) if cfg.text else torch.zeros(len(text), text.shape[1])
        self.register_buffer("text", frozen, persistent=False)  # fixed input, not part of the checkpoint
        self.id_embedding = nn.Embedding(int(ids.max()) + 1, half)
        self.text_projection = nn.Linear(text.shape[1], half)
        self.position = nn.Embedding(cfg.history, cfg.hidden)
        self.attention = nn.Sequential(nn.Linear(cfg.hidden, cfg.hidden), nn.Tanh(), nn.Linear(cfg.hidden, 1))
        self.user_mlp = nn.Sequential(nn.Linear(2 * cfg.hidden, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, cfg.dim))
        self.item_mlp = nn.Sequential(nn.Linear(cfg.hidden, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, cfg.dim))

    def item_input(self, items: Tensor, drop_ids: bool) -> Tensor:
        ids = self.ids[items]
        if drop_ids and self.cfg.id_dropout > 0:
            ids = ids.masked_fill(torch.rand(len(ids)) < self.cfg.id_dropout, 0)
        return torch.cat([self.id_embedding(ids), self.text_projection(self.text[items])], dim=1)

    def user_vectors(self, x: Tensor, segment: Tensor, position: Tensor, newest: Tensor, n: int) -> Tensor:
        """Attention pooling over each segment's items (a segment softmax), plus the newest item."""
        h = x + self.position(position)
        a = self.attention(h).squeeze(1)
        # subtracting each segment's maximum keeps exp() stable and does not change the weights
        top = torch.full((n,), float("-inf")).scatter_reduce(0, segment, a.detach(), reduce="amax", include_self=True)
        w = torch.exp(a - top[segment])
        w = w / torch.zeros(n).index_add(0, segment, w)[segment]
        pooled = torch.zeros(n, h.shape[1]).index_add(0, segment, h * w.unsqueeze(1))
        return F.normalize(self.user_mlp(torch.cat([pooled, h[newest]], dim=1)), dim=1)

    def item_vectors(self, x: Tensor) -> Tensor:
        return F.normalize(self.item_mlp(x), dim=1)

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def all_items(self, chunk: int = 65536) -> Tensor:
        n = len(self.ids)
        batches = [torch.arange(i, min(i + chunk, n)) for i in range(0, n, chunk)]
        return torch.cat([self.item_vectors(self.item_input(b, False)) for b in batches])

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def users(self, data: Data, rows: Ints) -> Tensor:
        return self.encode(histories(data, rows, self.cfg.history), len(rows))

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def users_from(self, lists: Sequence[Ints]) -> Tensor:
        return self.encode(pack(lists, self.cfg.history), len(lists))

    def encode(self, packed: tuple[Ints, Ints, Ints, Ints], n: int) -> Tensor:
        items, segment, position, newest = (torch.from_numpy(a) for a in packed)
        return self.user_vectors(self.item_input(items, False), segment, position, newest, n)


def candidate_log_q(data: Data, targets: Ints, available: NDArray[np.bool_], batch: int, uniform: int) -> Tensor:
    """log of each item's probability of being one sampled candidate: a mix of in-batch targets (by frequency) and
    uniform draws over the items available before the cutoff."""
    frequency = np.bincount(targets, minlength=data.n_items) / len(targets)
    q = (batch * frequency + uniform * available / available.sum()) / (batch + uniform)
    return torch.from_numpy(np.log(np.maximum(q, 1e-12))).float()


def batch_loss(model: TwoTower, data: Data, rows: Ints, uniform: Tensor, log_q: Tensor) -> Tensor:
    cfg = model.cfg
    hist, segment, position, newest = histories(data, rows, cfg.history)
    targets = torch.from_numpy(data.item[rows])
    every = torch.cat([torch.from_numpy(hist), targets, uniform])
    unique, inverse = torch.unique(every, return_inverse=True)
    x = model.item_input(unique, drop_ids=True)  # each item encoded once per batch
    n_hist, n = len(hist), len(rows)
    users = model.user_vectors(
        x[inverse[:n_hist]], torch.from_numpy(segment), torch.from_numpy(position), torch.from_numpy(newest), n
    )
    candidates = torch.cat([targets, uniform])
    items = model.item_vectors(x[inverse[n_hist:]])
    logits = users @ items.T / cfg.temperature
    if cfg.logq:
        logits = logits - log_q[candidates]
    # another copy of the user's own target is not a negative
    same = targets.unsqueeze(1) == candidates.unsqueeze(0)
    same[:, :n] &= ~torch.eye(n, dtype=torch.bool)
    logits = logits.masked_fill(same, float("-inf"))
    return F.cross_entropy(logits, torch.arange(n))


def recommender(model: TwoTower, available_at: Ints) -> Recommender:
    """Exact top items by dot product, among the items already available at each event's time."""
    model.eval()
    items = model.all_items()
    available = torch.from_numpy(available_at)

    def recommend(es: EvalSet, index: Ints) -> Sequence[Ints]:
        rows = es.rows[index]
        scores = model.users(es.data, rows) @ items.T
        scores.masked_fill_(available.unsqueeze(0) > torch.from_numpy(es.data.ts[rows]).unsqueeze(1), float("-inf"))
        need = min(K + int(es.data.prior[rows].max()), scores.shape[1])  # room to drop items already seen
        return [t.numpy().astype(np.int64) for t in torch.topk(scores, need, dim=1).indices]

    return recommend


def training_rows(data: Data, cutoff: int, train_days: int | None) -> Ints:
    """Events before the cutoff that have a history, optionally only recent ones."""
    mask = (data.ts < cutoff) & (data.prior >= 1)
    if train_days is not None:
        mask &= data.ts >= cutoff - train_days * DAY_MS
    return np.flatnonzero(mask)


def monitor_recall(model: TwoTower, monitor: EvalSet, backfill: Ints) -> float:
    ranks = evaluate(recommender(model, monitor.data.available_at), monitor, backfill).rank
    return float(per_user(monitor.users, per_event(ranks))[1][:, METRICS.index("recall@100")].mean())


def train(
    cfg: Config, data: Data, text: NDArray[np.float32], cutoff: int, monitor: EvalSet | None, backfill: Ints
) -> tuple[TwoTower, list[dict[str, float]]]:
    """Train on events before `cutoff`, stop early on the monitor events' Recall@100, return the best epoch.
    Without a monitor, train exactly `max_epochs` and return the last one."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    rows = training_rows(data, cutoff, cfg.train_days)
    available = data.available_at < cutoff
    log_q = candidate_log_q(data, data.item[rows], available, cfg.batch, cfg.uniform_negatives)
    pool = np.flatnonzero(available)
    model = TwoTower(cfg, vocabulary(data, cutoff, cfg.id_min_count), text)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    log: list[dict[str, float]] = []
    best, waited = -1.0, 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(cfg.max_epochs):
        started, losses = time.time(), []
        model.train()
        order = rng.permutation(rows)
        for start in range(0, len(order) - cfg.batch + 1, cfg.batch):
            uniform = torch.from_numpy(rng.choice(pool, cfg.uniform_negatives))
            loss = batch_loss(model, data, order[start : start + cfg.batch], uniform, log_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        entry = {"epoch": epoch, "loss": float(np.mean(losses)), "seconds": time.time() - started}
        if monitor is not None:
            entry["recall@100"] = monitor_recall(model, monitor, backfill)
        log.append(entry)
        print(f"{cfg.name} seed {cfg.seed}: " + ", ".join(f"{k} {v:.4g}" for k, v in entry.items()), flush=True)
        if monitor is None:
            continue
        recall = entry["recall@100"]
        if recall > best:
            best, waited = recall, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    if monitor is not None:
        model.load_state_dict(best_state)
    return model, log
