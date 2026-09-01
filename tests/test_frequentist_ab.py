"""Tests for the frequentist A/B module: cross-checked against scipy."""

import numpy as np
import pytest
from scipy import stats

from expkit.frequentist_ab import (
    chi2_conversion,
    cohens_d,
    run_ab_test,
    sample_size_two_means,
    sample_size_two_proportions,
    welch_ttest,
)
from expkit.simulate import SimulationConfig, simulate_marketing_experiment


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 1.3, 400)
    y = rng.normal(1.4, 0.9, 350)
    ours = welch_ttest(y, x)
    ref = stats.ttest_ind(y, x, equal_var=False)
    assert ours["t"] == pytest.approx(ref.statistic, abs=1e-10)
    assert ours["p"] == pytest.approx(ref.pvalue, abs=1e-12)
    assert ours["df"] == pytest.approx(ref.df, abs=1e-9)


def test_welch_ci_contains_true_diff():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, 2000)
    y = rng.normal(0.3, 1.0, 2000)
    res = welch_ttest(y, x)
    assert res["ci_low"] <= 0.3 <= res["ci_high"]
    assert res["p"] < 0.05


def test_chi2_matches_scipy():
    obs = np.array([[120, 380], [160, 340]])
    ours = chi2_conversion(obs[0, 0], obs[0].sum(), obs[1, 0], obs[1].sum())
    ref = stats.chi2_contingency(obs, correction=False)
    assert ours["chi2"] == pytest.approx(ref.statistic, abs=1e-10)
    assert ours["p"] == pytest.approx(ref.pvalue, abs=1e-12)


def test_run_ab_recovers_rct_effect(rct_dataset):
    ests, covered = [], 0
    for seed in range(10):
        cfg = SimulationConfig(n_users=2000, seed=100 + seed, randomized=True)
        ds = simulate_marketing_experiment(cfg)
        ab = run_ab_test(ds.user_level(), "post_mean_rev", log_transform=True)
        ests.append(ab.diff)
        covered += ab.ci_low <= 0.18 <= ab.ci_high
    assert abs(np.mean(ests) - 0.18) < 0.03
    assert covered >= 8
    # fixture dataset: point estimate within tolerance of truth
    ab = run_ab_test(rct_dataset.user_level(), "post_mean_rev", log_transform=True)
    assert abs(ab.diff - 0.18) < 0.05
    assert ab.lift_pct == pytest.approx((np.exp(ab.diff) - 1) * 100)


def test_naive_ab_biased_in_quasi(quasi_dataset):
    u = quasi_dataset.user_level()
    ab = run_ab_test(u, "post_mean_rev", log_transform=True)
    truth = quasi_dataset.truth["log_ate"]
    # selection bias makes the naive estimate overshoot substantially
    assert ab.diff - truth > 0.15


def test_sample_size_monotonic():
    small = sample_size_two_means(0.2, 1.0)
    big = sample_size_two_means(0.5, 1.0)
    assert big < small
    n = sample_size_two_means(0.3, 1.0, alpha=0.05, power=0.8)
    assert 150 <= n <= 200  # known ~175 for d=0.3, sd=1


def test_sample_size_proportions():
    n = sample_size_two_proportions(0.10, 0.14)
    assert 800 <= n <= 1200  # classic MDE example ~ 1000-1100/arm


def test_cohens_d_sign():
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0, 6.0])
    assert cohens_d(y, x) > 0
