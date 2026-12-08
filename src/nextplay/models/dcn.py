"""A DCN-v2 ranker over dense features (Wang et al., WWW 2021), with isotonic calibration.

Cross layers compute x_{l+1} = x_0 * (W_l x_l + b_l) + x_l, which builds explicit feature interactions of bounded
degree; a parallel MLP learns the rest. Trained with a pointwise logistic loss, so its output can be read as a
probability once calibrated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy.optimize import isotonic_regression
from torch import Tensor, nn

from nextplay.eval.metrics import METRICS, per_event

Floats = NDArray[np.float32]


@dataclass(frozen=True)
class Config:
    cross: int = 2
    hidden: tuple[int, ...] = (64, 32)
    dropout: float = 0.1
    batch_events: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 20
    patience: int = 3
    seed: int = 0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class DCNv2(nn.Module):  # type: ignore[misc,unused-ignore]
    def __init__(self, cfg: Config, mean: Tensor, std: Tensor) -> None:
        super().__init__()
        self.cfg = cfg
        width = len(mean)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.cross = nn.ModuleList(nn.Linear(width, width) for _ in range(cfg.cross))
        layers: list[nn.Module] = []
        last = width
        for h in cfg.hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            last = h
        self.deep = nn.Sequential(*layers)
        self.head = nn.Linear(width + last, 1)

    def forward(self, x: Tensor) -> Tensor:
        x0 = (x - self.mean) / self.std
        crossed = x0
        for layer in self.cross:
            crossed = x0 * layer(crossed) + crossed
        return self.head(torch.cat([crossed, self.deep(x0)], dim=-1)).squeeze(-1)


@torch.no_grad()  # type: ignore[untyped-decorator]
def predict(model: DCNv2, x: Floats, chunk: int = 2048) -> Floats:
    """Logits of shape (events, candidates)."""
    model.eval()
    parts = [model(torch.from_numpy(x[i : i + chunk])).numpy() for i in range(0, len(x), chunk)]
    return np.concatenate(parts)


def target_ranks(logits: Floats, labels: NDArray[np.bool_]) -> NDArray[np.int64]:
    """0-based rank of each event's target after reordering (ties keep retrieval order); -1 if not a candidate."""
    order = np.argsort(-logits, axis=1, kind="stable")
    ordered = np.take_along_axis(labels, order, axis=1)
    return np.where(ordered.any(axis=1), ordered.argmax(axis=1), -1).astype(np.int64)


def ndcg10(logits: Floats, labels: NDArray[np.bool_]) -> float:
    return float(per_event(target_ranks(logits, labels))[:, METRICS.index("ndcg@10")].mean())


def train(
    cfg: Config, x: Floats, labels: NDArray[np.bool_], stop_x: Floats, stop_labels: NDArray[np.bool_]
) -> tuple[DCNv2, list[dict[str, float]]]:
    """Fit on events whose target is among the candidates; stop early on the NDCG@10 of separate events."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    usable = np.flatnonzero(labels.any(axis=1))
    assert len(usable), "no training event has its target among the candidates"
    sample = x[rng.choice(usable, min(len(usable), 5000), replace=False)].reshape(-1, x.shape[2])
    mean = torch.from_numpy(sample.mean(axis=0))
    std = torch.from_numpy(np.maximum(sample.std(axis=0), 1e-6))
    model = DCNv2(cfg, mean, std)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    log: list[dict[str, float]] = []
    best, waited = -1.0, 0
    best_state: dict[str, Tensor] = {}
    for epoch in range(cfg.max_epochs):
        model.train()
        order, losses = rng.permutation(usable), []
        for start in range(0, len(order), cfg.batch_events):
            index = order[start : start + cfg.batch_events]
            target = torch.from_numpy(labels[index]).float()
            loss = F.binary_cross_entropy_with_logits(model(torch.from_numpy(x[index])), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        score = ndcg10(predict(model, stop_x), stop_labels)
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), "ndcg@10": score})
        if score > best:
            best, waited = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, log


def sigmoid(logits: Floats) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))


@dataclass
class Calibrator:
    """A monotone step function from raw probability to calibrated probability."""

    x: NDArray[np.float64]
    y: NDArray[np.float64]

    def __call__(self, p: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.interp(p, self.x, self.y)


def fit_calibrator(p: NDArray[np.float64], labels: NDArray[np.bool_]) -> Calibrator:
    order = np.argsort(p.ravel(), kind="stable")
    x = p.ravel()[order]
    fitted = isotonic_regression(labels.ravel()[order].astype(np.float64)).x
    # keep only the ends of each flat step
    change = np.flatnonzero(np.diff(fitted) != 0)
    keep = np.unique(np.concatenate([[0, len(x) - 1], change, change + 1]))
    return Calibrator(x[keep], fitted[keep])


def calibration_report(p: NDArray[np.float64], labels: NDArray[np.bool_], bins: int = 15) -> dict[str, Any]:
    """Brier score, expected calibration error and a reliability table. Bins hold equal numbers of predictions,
    because positives are so rare that equal-width bins would put nearly everything in the first one."""
    p, y = p.ravel(), labels.ravel().astype(np.float64)
    order = np.argsort(p, kind="stable")
    table = []
    ece = 0.0
    for part in np.array_split(order, bins):
        if len(part) == 0:
            continue
        predicted, observed = float(p[part].mean()), float(y[part].mean())
        ece += len(part) / len(p) * abs(predicted - observed)
        table.append({"predicted": predicted, "observed": observed, "n": int(len(part))})
    return {"brier": float(np.mean((p - y) ** 2)), "ece": ece, "reliability": table}


def group_auc(logits: Floats, labels: NDArray[np.bool_]) -> float:
    """Mean over events of the share of other candidates the target outscores (events with a target only)."""
    has = labels.any(axis=1)
    s, y = logits[has], labels[has]
    target = s[y][:, None]
    below = ((s < target) & ~y).sum(axis=1) + 0.5 * ((s == target) & ~y).sum(axis=1)
    return float(np.mean(below / (y.shape[1] - 1)))
