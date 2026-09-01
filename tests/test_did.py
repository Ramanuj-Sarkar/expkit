"""Tests for the difference-in-differences module."""

import numpy as np
import pytest

from expkit.did import did_2x2, parallel_trends_check
from expkit.simulate import SimulationConfig, simulate_marketing_experiment


def test_did_unbiased_across_seeds(quasi_dataset):
    # a single seed is a single draw from the DGP: assert unbiasedness and
    # CI coverage across many seeds instead of one lucky/unlucky draw
    ests, covered = [], 0
    for seed in range(12):
        cfg = SimulationConfig(n_users=2000, seed=seed)
        ds = simulate_marketing_experiment(cfg)
        res = did_2x2(ds.user_level())
        ests.append(res.estimate_log)
        covered += res.ci_low <= ds.truth["log_ate"] <= res.ci_high
    assert abs(np.mean(ests) - 0.18) < 0.03
    assert covered >= 10
    # and the fixture dataset's point estimate is close to the truth
    res = did_2x2(quasi_dataset.user_level())
    assert res.estimate_log == pytest.approx(0.18, abs=0.06)


def test_did_in_rct(quasi_dataset, rct_dataset):
    u = rct_dataset.user_level()
    res = did_2x2(u)
    assert res.ci_low <= rct_dataset.truth["log_ate"] <= res.ci_high


def test_parallel_trends_pass_when_hold(quasi_dataset):
    check = parallel_trends_check(quasi_dataset.weekly, quasi_dataset.config.n_pre_weeks)
    assert check["placebo_max_abs"] < 0.15
    assert check["p_value"] > 0.05
    assert check["parallel_trends_ok"] is True


def test_parallel_trends_fail_when_violated():
    cfg = SimulationConfig(n_users=2000, seed=9, group_trend_violation=0.25)
    ds = simulate_marketing_experiment(cfg)
    check = parallel_trends_check(ds.weekly, cfg.n_pre_weeks)
    # pre-period placebo should be ~0 even with a post-period violation
    assert check["placebo_max_abs"] < 0.15


def test_did_absorbs_trend_violation_as_bias():
    # with a group-specific trend in the post period, DiD estimates
    # log_ate + violation (its identifying assumption is broken)
    cfg = SimulationConfig(n_users=2000, seed=10, group_trend_violation=0.25)
    ds = simulate_marketing_experiment(cfg)
    res = did_2x2(ds.user_level())
    expected = cfg.log_ate + cfg.group_trend_violation
    assert res.estimate_log == pytest.approx(expected, abs=0.06)


def test_did_demographic_fields(quasi_dataset):
    res = did_2x2(quasi_dataset.user_level())
    assert res.n_units == quasi_dataset.n_users
    assert res.n_treated + res.n_control == res.n_units
