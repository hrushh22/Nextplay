"""Offline A/B replay statistics, as pre-registered: assignment, sample-ratio check, effect with CIs (Welch and
bootstrap), CUPED variance reduction, minimum detectable effect, A/A false-positive check and a peeking simulation.

All functions take per-user numbers (for example each user's hit@10 over their holdout events), so they can be
tested on synthetic data and run on real data later without change.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
SALT = "nextplay-ab:"


def treated(user_ids: Sequence[int | str] | NDArray[Any]) -> Bools:
    """True for the treatment arm: a user is control when sha256(salt + id) is even."""
    return np.array([int(hashlib.sha256(f"{SALT}{u}".encode()).hexdigest(), 16) % 2 == 1 for u in user_ids])


def sample_ratio_p(n_control: int, n_treatment: int) -> float:
    """Chi-square test of the 50/50 split; a p-value below 0.001 marks the experiment invalid."""
    expected = (n_control + n_treatment) / 2
    return float(stats.chisquare([n_control, n_treatment], [expected, expected]).pvalue)


@dataclass
class Effect:
    diff: float
    lo: float
    hi: float
    p: float


def welch(control: Floats, treatment: Floats, alpha: float = 0.05) -> Effect:
    diff = float(treatment.mean() - control.mean())
    vc, vt = control.var(ddof=1) / len(control), treatment.var(ddof=1) / len(treatment)
    se = float(np.sqrt(vc + vt))
    df = (vc + vt) ** 2 / (vc**2 / (len(control) - 1) + vt**2 / (len(treatment) - 1))
    half = float(stats.t.ppf(1 - alpha / 2, df)) * se
    p = float(2 * stats.t.sf(abs(diff) / se, df)) if se > 0 else 1.0
    return Effect(diff, diff - half, diff + half, p)


def bootstrap(
    control: Floats, treatment: Floats, resamples: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> Effect:
    rng = np.random.default_rng(seed)
    diffs = np.empty(resamples)
    for i in range(resamples):
        diffs[i] = rng.choice(treatment, len(treatment)).mean() - rng.choice(control, len(control)).mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return Effect(float(treatment.mean() - control.mean()), float(lo), float(hi), p)


def cuped(y: Floats, covariate: Floats) -> Floats:
    """y minus theta times the centred covariate, theta = cov(y, x) / var(x), fitted on all users together. The
    covariate must come from before the experiment, so it is independent of the arm."""
    theta = float(np.cov(y, covariate, ddof=1)[0, 1] / covariate.var(ddof=1))
    return y - theta * (covariate - covariate.mean())


def minimum_detectable_effect(
    sigma: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8, correlation: float = 0.0
) -> float:
    """Smallest true difference detected with the given power by a two-sided test. CUPED with a covariate of
    correlation `correlation` shrinks the variance by 1 - correlation^2."""
    z = float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))
    return z * sigma * float(np.sqrt(1 - correlation**2)) * float(np.sqrt(2.0 / n_per_arm))


def aa_false_positive_rate(values: Floats, resplits: int = 1000, seed: int = 0, alpha: float = 0.05) -> float:
    """Split the same users at random into two arms, many times; the share of 'significant' differences should be
    close to alpha."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(resplits):
        arm = rng.permutation(len(values)) % 2 == 1
        hits += welch(values[~arm], values[arm]).p < alpha
    return hits / resplits


def peeking_false_positive_rate(
    n_users: int = 4000, looks: int = 14, simulations: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """No true effect. Users arrive evenly over `looks` days and the test is checked every day: stopping at the
    first p < alpha inflates false positives. A Bonferroni split of alpha across looks does not."""
    rng = np.random.default_rng(seed)
    naive = corrected = 0
    for _ in range(simulations):
        values = rng.normal(size=n_users)
        arm = np.arange(n_users) % 2 == 1
        rng.shuffle(arm)
        p_values = []
        for look in range(1, looks + 1):
            n = n_users * look // looks
            a, b = values[:n][~arm[:n]], values[:n][arm[:n]]
            p_values.append(welch(a, b).p)
        naive += min(p_values) < alpha
        corrected += min(p_values) < alpha / looks
    return {"naive": naive / simulations, "bonferroni": corrected / simulations}
