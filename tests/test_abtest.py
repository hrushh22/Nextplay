import numpy as np
import pytest

from nextplay import abtest


def test_assignment_is_stable_and_balanced() -> None:
    users = np.arange(20_000)
    arm = abtest.treated(users)
    assert np.array_equal(arm, abtest.treated(users))
    assert abs(arm.mean() - 0.5) < 0.02
    assert abtest.sample_ratio_p(int((~arm).sum()), int(arm.sum())) > 0.001
    assert abtest.sample_ratio_p(5000, 5600) < 0.001  # a lopsided split is flagged


def test_welch_covers_a_true_effect_at_the_stated_rate_and_bootstrap_agrees() -> None:
    rng = np.random.default_rng(0)
    covered = 0
    for _ in range(300):
        e = abtest.welch(rng.normal(0.0, 1, 500), rng.normal(0.2, 1, 500))
        covered += e.lo < 0.2 < e.hi
    assert 0.92 < covered / 300 < 0.98
    control, treatment = rng.normal(0.0, 1, 3000), rng.normal(0.2, 1, 3000)
    w, b = abtest.welch(control, treatment), abtest.bootstrap(control, treatment, resamples=1000)
    assert w.p < 0.01 and w.diff == pytest.approx(b.diff)
    assert abs(w.lo - b.lo) < 0.03 and abs(w.hi - b.hi) < 0.03


def test_cuped_shrinks_variance_without_moving_the_mean() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000)
    y = 0.8 * x + rng.normal(scale=0.6, size=5000)
    adjusted = abtest.cuped(y, x)
    assert adjusted.mean() == pytest.approx(y.mean())
    assert adjusted.var() < 0.5 * y.var()


def test_minimum_detectable_effect_matches_simulation() -> None:
    sigma, n = 1.0, 2000
    mde = abtest.minimum_detectable_effect(sigma, n)
    assert mde == pytest.approx(2.8 * np.sqrt(2 / n), rel=0.02)
    assert abtest.minimum_detectable_effect(sigma, n, correlation=0.6) == pytest.approx(0.8 * mde, rel=0.01)
    rng = np.random.default_rng(2)
    detected = np.mean([abtest.welch(rng.normal(0, sigma, n), rng.normal(mde, sigma, n)).p < 0.05 for _ in range(400)])
    assert 0.74 < detected < 0.86


def test_aa_rate_is_near_alpha_and_peeking_inflates_it() -> None:
    values = np.random.default_rng(3).normal(size=2000)
    assert abtest.aa_false_positive_rate(values, resplits=400) < 0.09
    rates = abtest.peeking_false_positive_rate(n_users=1000, looks=10, simulations=300)
    assert rates["naive"] > 0.12 and rates["bonferroni"] < 0.08
