"""Semantic item IDs: a residual-quantised autoencoder over item text embeddings (Rajput et al., NeurIPS 2023).

Each item gets `levels` codes, the nearest codebook entry at each level to what is left after the earlier levels,
so items with similar text share their first codes. Items that end up with identical codes get a last code that
tells them apart (the position within the group), so every item has a unique ID of `levels + 1` tokens. The
autoencoder sees item text only, never interactions, so an item with no history still gets a meaningful ID.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

Floats = NDArray[np.float32]
Ints = NDArray[np.int64]


@dataclass(frozen=True)
class Config:
    levels: int = 3
    codes: int = 256
    latent: int = 32
    hidden: int = 256
    beta: float = 0.25
    epochs: int = 60
    batch: int = 1024
    lr: float = 1e-3
    seed: int = 0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class RQVAE(nn.Module):  # type: ignore[misc,unused-ignore]
    def __init__(self, cfg: Config, in_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(nn.Linear(in_dim, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, cfg.latent))
        self.decoder = nn.Sequential(nn.Linear(cfg.latent, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, in_dim))
        self.codebooks = nn.Parameter(torch.randn(cfg.levels, cfg.codes, cfg.latent) * 0.1)
        self.register_buffer("ready", torch.zeros(()), persistent=False)

    def quantize(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        """(quantised z, codebook loss, codes of shape (n, levels), residual before each level)."""
        residual, total, loss = z, torch.zeros_like(z), z.new_zeros(())
        codes, residuals = [], []
        for level in range(self.cfg.levels):
            book = self.codebooks[level]
            distance = (residual.pow(2).sum(1, keepdim=True) - 2 * residual @ book.T + book.pow(2).sum(1)).detach()
            index = distance.argmin(1)
            chosen = book[index]
            loss = loss + F.mse_loss(chosen, residual.detach()) + self.cfg.beta * F.mse_loss(residual, chosen.detach())
            residuals.append(residual.detach())
            codes.append(index)
            total = total + chosen
            residual = residual - chosen.detach()
        return total, loss, torch.stack(codes, dim=1), residuals

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        z = self.encoder(x)
        total, loss, codes, residuals = self.quantize(z)
        straight = z + (total - z).detach()  # gradients reach the encoder as if quantisation were the identity
        return self.decoder(straight), loss, codes, residuals


def train(cfg: Config, x: Floats, device: str = "cpu") -> tuple[RQVAE, list[dict[str, float]]]:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = RQVAE(cfg, x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    data = torch.from_numpy(x).to(device)
    log: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        used = torch.zeros(cfg.levels, cfg.codes, dtype=torch.bool, device=device)
        losses = []
        order = rng.permutation(len(x))
        for start in range(0, len(order), cfg.batch):
            batch = data[torch.from_numpy(order[start : start + cfg.batch]).to(device)]
            if epoch == 0 and start == 0:  # start each codebook from real residuals instead of noise
                with torch.no_grad():
                    z = model.encoder(batch)
                    for level in range(cfg.levels):
                        pick = torch.randint(0, len(z), (cfg.codes,), device=device)
                        model.codebooks.data[level] = z[pick]
                        index = ((z[:, None, :] - model.codebooks.data[level][None]).pow(2).sum(2)).argmin(1)
                        z = z - model.codebooks.data[level][index]
            recon, codebook_loss, codes, _ = model(batch)
            loss = F.mse_loss(recon, batch) + codebook_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            for level in range(cfg.levels):
                used[level, codes[:, level]] = True
        with torch.no_grad():  # dead codes (never chosen this epoch) restart from random residuals
            sample = data[torch.from_numpy(rng.choice(len(x), min(len(x), 4096), replace=False)).to(device)]
            _, _, _, residuals = model.quantize(model.encoder(sample))
            for level in range(cfg.levels):
                dead = (~used[level]).nonzero().flatten()
                if len(dead):
                    pick = torch.randint(0, len(sample), (len(dead),), device=device)
                    model.codebooks.data[level, dead] = residuals[level][pick]
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), "dead_codes": float((~used).sum())})
    return model.cpu(), log


@torch.no_grad()  # type: ignore[untyped-decorator]
def assign(model: RQVAE, x: Floats, chunk: int = 65536) -> Ints:
    """(items, levels) codes, with the first codes taken from the quantiser."""
    model.eval()
    out = [
        model.quantize(model.encoder(torch.from_numpy(x[i : i + chunk])))[2].numpy() for i in range(0, len(x), chunk)
    ]
    return np.concatenate(out).astype(np.int64)


def unique_ids(codes: Ints, size: int) -> Ints:
    """Append the position within each group of identical codes, so every item has a distinct ID. A group larger
    than `size` shares its last code among the overflow (reported by `collisions`)."""
    key = np.zeros(len(codes), np.int64)
    for level in range(codes.shape[1]):
        key = key * size + codes[:, level]
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    start = np.concatenate([[0], np.flatnonzero(np.diff(sorted_key)) + 1])
    group = np.repeat(np.arange(len(start)), np.diff(np.append(start, len(key))))
    rank = np.arange(len(key)) - start[group]
    last = np.empty(len(codes), np.int64)
    last[order] = np.minimum(rank, size - 1)
    return np.concatenate([codes, last[:, None]], axis=1)


def collisions(ids: Ints) -> int:
    """Items whose full ID is shared with another item."""
    return int(len(ids) - len(np.unique(ids, axis=0)))
