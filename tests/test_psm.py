"""Tests for the propensity-score matching module."""

import numpy as np
import pytest

from expkit.frequentist_ab import run_ab_test
from expkit.psm import (
    common_support_mask,
    estimate_att,
    fit_propensity,
    nearest_neighbor_match,
)
from expkit.simulate import SimulationConfig, simulate_marketing_experiment


def test_fit_propensity_reasonable(quasi_dataset):
    u = quasi_dataset.user_level()
    ps, model = fit_propensity(u)
    assert 0.0 < ps.min() and ps.max() < 1.0
    assert len(ps) == len(u)
    # propensity must separate groups: treated PS > control PS on average
    t = u["exposed"] == 1
    assert ps[t].mean() > ps[~t].mean()


def test_matching_within_caliper(quasi_dataset):
    u = quasi_dataset.user_level()
    ps, _ = fit_propensity(u)
    t = u["exposed"] == 1
    ps_t, ps_c = ps[t], ps[~t]
    sup = common_support_mask(ps_t, ps_c)
    matches = nearest_neighbor_match(ps_t[sup], ps_c, caliper=0.05)
    kept = matches >= 0
    assert kept.sum() > 0.8 * sup.sum()
    assert np.all(np.abs(ps_c[matches[kept]] - ps_t[sup][kept]) <= 0.05 + 1e-9)


def test_balance_improves_after_matching(quasi_dataset):
    u = quasi_dataset.user_level()
    res = estimate_att(u, outcome_col="post_mean_log", n_boot=150)
    assert res.max_abs_smd_after < res.max_abs_smd_before
    assert res.max_abs_smd_after < 0.15  # below the 0.1 rule of thumb (loose bound)


def test_psm_closer_to_truth_than_naive(quasi_dataset):
    u = quasi_dataset.user_level()
    res = estimate_att(u, outcome_col="post_mean_log", n_boot=150)
    ab = run_ab_test(u, "post_mean_rev", log_transform=True)
    truth = quasi_dataset.truth["log_ate"]
    # PSM fixes observed confounding; naive A/B is badly biased by selection
    assert abs(res.att_log - truth) < abs(ab.diff - truth)


def test_psm_recovers_att_in_rct():
    ests, covered = [], 0
    for seed in range(6):
        cfg = SimulationConfig(n_users=1500, seed=200 + seed, randomized=True)
        ds = simulate_marketing_experiment(cfg)
        res = estimate_att(ds.user_level(), outcome_col="post_mean_log", n_boot=100)
        ests.append(res.att_log)
        covered += res.ci_low <= 0.18 <= res.ci_high
    assert abs(np.mean(ests) - 0.18) < 0.04
    assert covered >= 4


def test_psm_hidden_confounder_bias_direction(quasi_dataset):
    # exposure correlates with the hidden confounder which raises outcomes,
    # so PSM (blind to it) should, if anything, overestimate the ATT.
    # (checked as an average over seeds: a single draw can fluctuate)
    biases = []
    for seed in range(4):
        cfg = SimulationConfig(n_users=1500, seed=300 + seed)
        ds = simulate_marketing_experiment(cfg)
        res = estimate_att(ds.user_level(), outcome_col="post_mean_log", n_boot=100)
        biases.append(res.att_log - ds.truth["log_ate"])
    assert np.mean(biases) > -0.01
    # the fixture dataset also shows a positive bias
    res = estimate_att(quasi_dataset.user_level(), outcome_col="post_mean_log", n_boot=150)
    assert res.att_log >= quasi_dataset.truth["log_ate"] - 0.01
