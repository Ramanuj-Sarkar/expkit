"""Tests for the data-generating process."""

import numpy as np
import pytest

from expkit.simulate import (
    OBSERVED_COVARIATES,
    SimulationConfig,
    simulate_marketing_experiment,
)


def test_shapes():
    cfg = SimulationConfig(n_users=500, seed=0)
    ds = simulate_marketing_experiment(cfg)
    n_weeks = cfg.n_pre_weeks + cfg.n_post_weeks
    assert len(ds.weekly) == 500 * n_weeks
    assert len(ds.users) == 500
    assert set(ds.weekly["period"].unique()) == {"pre", "post"}
    assert set(ds.weekly["group"].unique()) == {"control", "treated"}
    for col in OBSERVED_COVARIATES:
        assert col in ds.weekly.columns
        assert col in ds.users.columns
    assert "hidden_confounder" not in ds.user_level().columns
    assert "hidden_confounder" in ds.user_level(include_hidden=True).columns


def test_deterministic():
    a = simulate_marketing_experiment(SimulationConfig(n_users=300, seed=11))
    b = simulate_marketing_experiment(SimulationConfig(n_users=300, seed=11))
    assert np.allclose(a.users["post_mean_log"], b.users["post_mean_log"])
    assert a.truth["exposure_rate"] == b.truth["exposure_rate"]


def test_selection_creates_imbalance(quasi_dataset):
    u = quasi_dataset.user_level()
    t = u["exposed"] == 1
    smd = (u.loc[t, "engagement"].mean() - u.loc[~t, "engagement"].mean()) / np.sqrt(
        (u.loc[t, "engagement"].var() + u.loc[~t, "engagement"].var()) / 2
    )
    assert abs(smd) > 0.2  # treated and control differ on a confounder


def test_rct_has_no_imbalance(rct_dataset):
    u = rct_dataset.user_level()
    t = u["exposed"] == 1
    smd = (u.loc[t, "engagement"].mean() - u.loc[~t, "engagement"].mean()) / np.sqrt(
        (u.loc[t, "engagement"].var() + u.loc[~t, "engagement"].var()) / 2
    )
    assert abs(smd) < 0.1


def test_post_shock_and_treatment_effect_present(quasi_dataset):
    w = quasi_dataset.weekly
    post = w[w["period"] == "post"]["revenue_log"].mean()
    pre = w[w["period"] == "pre"]["revenue_log"].mean()
    assert post - pre > 0.2  # common shock visible
    # treated gain relative to control in the post period
    gap_post = (
        w[(w["period"] == "post") & (w["group"] == "treated")]["revenue_log"].mean()
        - w[(w["period"] == "post") & (w["group"] == "control")]["revenue_log"].mean()
    )
    gap_pre = (
        w[(w["period"] == "pre") & (w["group"] == "treated")]["revenue_log"].mean()
        - w[(w["period"] == "pre") & (w["group"] == "control")]["revenue_log"].mean()
    )
    assert gap_post - gap_pre > 0.1  # DiD signal positive


def test_truth_dict(quasi_dataset):
    assert quasi_dataset.truth["log_ate"] == quasi_dataset.config.log_ate
    assert quasi_dataset.truth["lift_pct"] == pytest.approx(
        (np.exp(quasi_dataset.config.log_ate) - 1) * 100
    )
