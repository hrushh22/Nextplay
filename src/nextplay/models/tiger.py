"""Generative retrieval over semantic IDs (TIGER, Rajput et al., NeurIPS 2023).

An encoder-decoder transformer reads the user's recent items as their semantic-ID tokens and writes the next
item's ID one token at a time. Decoding is a beam search constrained to a trie of real items, so every finished
beam is a catalogue item. A second trie holding only items with no training history gives the cold-item list that
the epsilon mix blends in.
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
from nextplay.models.twotower import histories, training_rows

NEG = float("-inf")


@dataclass(frozen=True)
class Config:
    name: str = "tiger"
    dim: int = 128
    heads: int = 4
    layers: int = 3
    feedforward: int = 512
    dropout: float = 0.1
    history: int = 20
    codes: int = 256
    levels: int = 4  # semantic levels plus the uniqueness code
    train_days: int | None = None
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 20
    patience: int = 3
    beam: int = 200
    seed: int = 0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class Trie:
    """The valid next codes after each prefix, for a set of items with distinct IDs. Exact for any subset of the
    catalogue: the last code need not be contiguous within a group."""

    def __init__(self, ids: Ints, items: Ints, size: int, device: str = "cpu") -> None:
        self.size, self.levels, self.device = size, ids.shape[1], device
        member = ids[items]
        self.valid = [torch.zeros(size**level, size, dtype=torch.bool) for level in range(self.levels - 1)]
        for level in range(self.levels - 1):
            self.valid[level][torch.from_numpy(self.key(member, level)), torch.from_numpy(member[:, level])] = True
        prefix = self.key(member, self.levels - 1)
        self.prefix_keys = np.unique(prefix)
        position = np.searchsorted(self.prefix_keys, prefix)
        self.last = torch.zeros(len(self.prefix_keys), size, dtype=torch.bool)
        self.last[torch.from_numpy(position), torch.from_numpy(member[:, -1])] = True
        full = prefix * size + member[:, -1]
        order = np.argsort(full, kind="stable")
        self.full_keys, self.sorted_items = full[order], items[order]
        self.keys_t = torch.from_numpy(self.prefix_keys).to(device)
        self.valid = [v.to(device) for v in self.valid]
        self.last = self.last.to(device)

    def key(self, codes: NDArray[np.int64], level: int) -> NDArray[np.int64]:
        """The prefix of length `level` as one integer."""
        key = np.zeros(len(codes), np.int64)
        for j in range(level):
            key = key * self.size + codes[:, j]
        return key

    def mask(self, prefix: Tensor, level: int) -> Tensor:
        """(rows, size) bool of the codes allowed at `level` after `prefix` of shape (rows, level). Rows whose prefix
        is not in the trie (dead beams) may return anything; their scores are already -inf."""
        key = torch.zeros(len(prefix), dtype=torch.long, device=prefix.device)
        for j in range(level):
            key = key * self.size + prefix[:, j]
        if level < self.levels - 1:
            return self.valid[level][key]
        position = torch.searchsorted(self.keys_t, key).clamp(max=len(self.keys_t) - 1)
        return self.last[position]

    def item(self, codes: NDArray[np.int64]) -> NDArray[np.int64]:
        """Item of each full code row (rows must be valid)."""
        full = self.key(codes, self.levels - 1) * self.size + codes[:, -1]
        return self.sorted_items[np.searchsorted(self.full_keys, full)]


class Tiger(nn.Module):  # type: ignore[misc,unused-ignore]
    def __init__(self, cfg: Config, ids: Ints) -> None:
        super().__init__()
        self.cfg = cfg
        size = cfg.codes
        self.register_buffer("ids", torch.from_numpy(ids))
        self.bos, vocabulary = 1 + cfg.levels * size, 2 + cfg.levels * size
        self.token = nn.Embedding(vocabulary, cfg.dim, padding_idx=0)
        self.level = nn.Embedding(cfg.levels + 1, cfg.dim)
        self.recency = nn.Embedding(cfg.history, cfg.dim)
        self.target_level = nn.Embedding(cfg.levels, cfg.dim)
        shape = (cfg.dim, cfg.heads, cfg.feedforward, cfg.dropout)
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(*shape, batch_first=True, norm_first=True) for _ in range(cfg.layers)
        )
        self.decoder = nn.ModuleList(
            nn.TransformerDecoderLayer(*shape, batch_first=True, norm_first=True) for _ in range(cfg.layers)
        )
        self.norm = nn.LayerNorm(cfg.dim)
        self.heads = nn.ModuleList(nn.Linear(cfg.dim, size) for _ in range(cfg.levels))

    def tokens(self, items: Tensor) -> Tensor:
        """Token ids of items (negative = padding) as (..., levels)."""
        ids = self.ids[items.clamp(min=0)] + 1 + torch.arange(self.cfg.levels, device=self.ids.device) * self.cfg.codes
        return torch.where(items[..., None] < 0, torch.zeros_like(ids), ids)

    def encode(self, history: Tensor) -> tuple[Tensor, Tensor]:
        """history: (batch, items) of item ids, oldest first, -1 for padding. Returns (memory, padding mask)."""
        n, length = history.shape
        tok = self.tokens(history)  # (n, length, levels)
        position = torch.arange(length - 1, -1, -1, device=self.ids.device).clamp(max=self.cfg.history - 1)
        x = (
            self.token(tok)
            + self.level(torch.arange(self.cfg.levels, device=self.ids.device))[None, None]
            + self.recency(position)[None, :, None]
        ).reshape(n, length * self.cfg.levels, self.cfg.dim)
        pad = (tok == 0).reshape(n, -1)
        for layer in self.encoder:
            x = layer(x, src_key_padding_mask=pad)
        return x, pad

    def decode(self, memory: Tensor, pad: Tensor, prefix: Tensor) -> Tensor:
        """prefix: (rows, steps) tokens already produced (without BOS). Returns the (rows, codes) logits for the
        next level, restricted to that level's codes."""
        rows, steps = prefix.shape
        device = self.ids.device
        inp = torch.cat([torch.full((rows, 1), self.bos, device=device), prefix], dim=1)
        x = self.token(inp) + self.target_level(torch.arange(steps + 1, device=device))[None]
        mask = torch.triu(torch.full((steps + 1, steps + 1), NEG, device=device), diagonal=1)
        for layer in self.decoder:
            x = layer(x, memory, tgt_mask=mask, memory_key_padding_mask=pad)
        return self.heads[steps](self.norm(x[:, -1]))

    def loss(self, history: Tensor, target: Tensor) -> Tensor:
        """Cross-entropy of every level of the target item's ID, given the earlier levels (teacher forcing)."""
        memory, pad = self.encode(history)
        codes = self.ids[target]
        total = torch.zeros((), device=self.ids.device)
        for level in range(self.cfg.levels):
            prefix = codes[:, :level] + 1 + torch.arange(level, device=self.ids.device) * self.cfg.codes
            total = total + F.cross_entropy(self.decode(memory, pad, prefix), codes[:, level])
        return total / self.cfg.levels

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def beam_search(self, history: Tensor, trie: Trie, beam: int) -> tuple[Tensor, Tensor]:
        """The `beam` best item IDs per user among the trie's items: (codes (n, beam, levels), log-probability).
        Rows with fewer valid items than `beam` end in -inf scores."""
        self.eval()
        n, size = history.shape[0], self.cfg.codes
        memory, pad = self.encode(history)
        device = self.ids.device
        codes = torch.zeros(n, 1, 0, dtype=torch.long, device=device)
        score = torch.zeros(n, 1, device=device)
        for level in range(self.cfg.levels):
            b = codes.shape[1]
            flat = codes.reshape(n * b, level)
            prefix = flat + 1 + torch.arange(level, device=device) * size
            logits = self.decode(memory.repeat_interleave(b, 0), pad.repeat_interleave(b, 0), prefix)
            allowed = trie.mask(flat, level)
            # a row with nothing allowed (a dead beam) would give NaN, so it is set to -inf explicitly
            logp = torch.where(
                allowed, torch.log_softmax(logits.masked_fill(~allowed, NEG), dim=-1), torch.tensor(NEG, device=device)
            )
            logp = logp.reshape(n, b, size)
            total = (score[:, :, None] + logp).reshape(n, b * size)
            top_score, top = torch.topk(total, min(beam, b * size), dim=1)
            parent, code = top // size, top % size
            codes = torch.cat([torch.gather(codes, 1, parent[:, :, None].expand(-1, -1, level)), code[:, :, None]], 2)
            score = top_score
        return codes, score


def history_matrix(data: Data, rows: Ints, length: int) -> Tensor:
    """(events, length) item ids before each event, oldest first, left-padded with -1."""
    items, segment, position, _ = histories(data, rows, length)
    out = np.full((len(rows), length), -1, np.int64)
    out[segment, length - 1 - position] = items
    return torch.from_numpy(out)


def mix(main: Ints, cold: Ints, epsilon: float, k: int = K) -> Ints:
    """A list of `k` items in which about `epsilon` of the positions, spread evenly, hold the best cold items; the
    other positions hold `main` in order. An item is never repeated."""
    out: list[int] = []
    taken: set[int] = set()
    main_i = cold_i = 0
    for j in range(k):
        want_cold = int((j + 1) * epsilon) > int(j * epsilon)
        for source, use in ((cold, want_cold), (main, True), (cold, True)):
            if not use:
                continue
            pointer = cold_i if source is cold else main_i
            while pointer < len(source) and int(source[pointer]) in taken:
                pointer += 1
            if pointer < len(source):
                item = int(source[pointer])
                out.append(item)
                taken.add(item)
                pointer += 1
            if source is cold:
                cold_i = pointer
            else:
                main_i = pointer
            if len(out) == j + 1:
                break
    return np.array(out, np.int64)


def beam_lists(model: Tiger, tree: Trie, es: EvalSet, chunk: int = 128) -> list[Ints]:
    """The beam-search items of every event in `es`, best first."""
    out: list[Ints] = []
    for start in range(0, len(es.rows), chunk):
        rows = es.rows[start : start + chunk]
        history = history_matrix(es.data, rows, model.cfg.history).to(model.ids.device)
        codes, score = model.beam_search(history, tree, model.cfg.beam)
        for c, s in zip(codes.cpu().numpy(), score.cpu().numpy(), strict=True):
            out.append(tree.item(c[np.isfinite(s)]))
    return out


def blended(main: list[Ints], cold: list[Ints] | None, epsilon: float, k: int) -> Recommender:
    """A recommender over precomputed lists (one per event of the eval set, in order), so every epsilon can be
    scored from one beam search."""

    def recommend(es: EvalSet, index: Ints) -> Sequence[Ints]:
        if epsilon > 0 and cold is not None:
            return [mix(main[i], cold[i], epsilon, k) for i in index]
        return [main[i] for i in index]

    return recommend


def recommender(model: Tiger, trie: Trie, cold_trie: Trie | None, epsilon: float) -> Recommender:
    """Beam search over all items (and over cold items only, if there are any), blended by `mix`."""

    def recommend(es: EvalSet, index: Ints) -> Sequence[Ints]:
        part = EvalSet(es.data, es.window, es.rows[index])
        main = beam_lists(model, trie, part)
        cold = beam_lists(model, cold_trie, part) if epsilon > 0 and cold_trie is not None else None
        return blended(main, cold, epsilon, model.cfg.beam)(part, np.arange(len(index)))

    return recommend


def monitor_recall(model: Tiger, trie: Trie, monitor: EvalSet, backfill: Ints) -> float:
    ranks = evaluate(recommender(model, trie, None, 0.0), monitor, backfill).rank
    return float(per_user(monitor.users, per_event(ranks))[1][:, METRICS.index("recall@100")].mean())


def train(
    cfg: Config, data: Data, ids: Ints, cutoff: int, trie: Trie, monitor: EvalSet, backfill: Ints, device: str = "cpu"
) -> tuple[Tiger, list[dict[str, float]]]:
    """Train on events before `cutoff`; stop early on the monitor events' Recall@100 (beam search, no epsilon)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    rows = training_rows(data, cutoff, cfg.train_days)
    model = Tiger(cfg, ids).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    log: list[dict[str, float]] = []
    best, waited = -1.0, 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(cfg.max_epochs):
        started, losses = time.time(), []
        model.train()
        order = rng.permutation(rows)
        for start in range(0, len(order) - cfg.batch + 1, cfg.batch):
            batch = order[start : start + cfg.batch]
            loss = model.loss(
                history_matrix(data, batch, cfg.history).to(device), torch.from_numpy(data.item[batch]).to(device)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        recall = monitor_recall(model, trie, monitor, backfill)
        entry = {"epoch": epoch, "loss": float(np.mean(losses)), "recall@100": recall, "seconds": time.time() - started}
        log.append(entry)
        print(f"{cfg.name} seed {cfg.seed}: " + ", ".join(f"{k} {v:.4g}" for k, v in entry.items()), flush=True)
        if recall > best:
            best, waited = recall, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, log
