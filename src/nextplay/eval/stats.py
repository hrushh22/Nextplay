"""Paired bootstrap over users, Holm correction and the equivalence test, as pre-registered."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

RESAMPLES = 10_000
SEED = 0
Floats = NDArray[np.float64]


def bootstrap_means(values: Floats, resamples: int = RESAMPLES, seed: int = SEED) -> Floats:
    """Resampled means of every column. Rows are users. The same seed gives the same resamples, so passing the
    per-user differences of two systems (or two systems in two calls) keeps the pairing."""
    matrix = values if values.ndim == 2 else values[:, None]
    n = len(matrix)
    rng = np.random.default_rng(seed)
    out = np.empty((resamples, matrix.shape[1]))
    for i in range(resamples):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        out[i] = counts @ matrix / n
    return out


def interval(samples: Floats, level: float = 0.95) -> tuple[float, float]:
    tail = (1 - level) / 2
    lo, hi = np.quantile(samples, [tail, 1 - tail])
    return float(lo), float(hi)


def p_value(samples: Floats) -> float:
    """Two-sided bootstrap p-value for a difference of zero."""
    return float(min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean())))


def holm(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Which hypotheses are rejected under Holm-Bonferroni."""
    rejected = [False] * len(p_values)
    for step, i in enumerate(sorted(range(len(p_values)), key=lambda j: p_values[j])):
        if p_values[i] > alpha / (len(p_values) - step):
            break
        rejected[i] = True
    return rejected


def verdict(samples: Floats, observed: float, rejected: bool, margin: float) -> str:
    """beats / loses / matches / inconclusive for a difference A - B."""
    if rejected:
        return "beats" if observed > 0 else "loses"
    lo, hi = interval(samples, 0.90)
    return "matches" if -margin < lo and hi < margin else "inconclusive"
