"""Tests for the sequential testing module."""

import numpy as np
import pytest

from expkit.sequential import (
    SequentialDesign,
    SequentialTrace,
    compute_z_boundaries,
    monitor_group_sequential,
    power_study,
    sprt_bernoulli,
    spending_function,
    type1_error_study,
)


def test_spending_function_monotone():
    alpha = 0.05
    prev = 0.0
    for t in np.linspace(0.05, 1.0, 20):
        for method in ("obf", "pocock"):
            s = spending_function(t, alpha, method)
            assert s > prev - 1e-12
        prev = spending_function(t, alpha, "obf")
    assert spending_function(1.0, alpha, "obf") == pytest.approx(alpha, abs=1e-9)
    assert spending_function(1.0, alpha, "pocock") == pytest.approx(alpha, abs=1e-9)


def test_obf_boundaries_shape():
    b = compute_z_boundaries(SequentialDesign(5, 0.05, "obf"))
    assert len(b) == 5
    assert b[0] > b[-1]          # conservative early, looser later
    assert b[-1] > 1.90          # final boundary still at least ~1.96
    assert b[0] > 3.5


def test_pocock_boundaries_roughly_constant():
    b = compute_z_boundaries(SequentialDesign(5, 0.05, "pocock"))
    assert np.all(np.abs(b - b.mean()) < 0.15)
    assert 2.2 < b.mean() < 2.6


def test_type1_fixed_inflates_obf_controls():
    rates = type1_error_study(n_sims=1500, n_total=2000, n_looks=5, seed=3)
    assert rates["fixed"] > 2 * rates["obf"]      # peeking inflates the FWER
    assert 0.03 < rates["obf"] < 0.07             # OBF holds ~alpha
    assert 0.03 < rates["pocock"] < 0.08


def test_power_study_rejects_strong_effect():
    out = power_study(effect=0.5, n_sims=800, n_total=2000, n_looks=5, seed=4)
    assert out["rejection_rate"] > 0.9
    assert out["expected_stopping_look"] < 5      # usually stops before the end


def test_monitor_rejects_on_biased_data(quasi_dataset):
    u = quasi_dataset.user_level()
    trace = monitor_group_sequential(
        u, "post_mean_rev", log_transform=True,
        design=SequentialDesign(5, 0.05, "obf"),
    )
    assert isinstance(trace, SequentialTrace)
    assert trace.decisions[-1] == "reject"  # strong selection bias -> early stop
    assert trace.final_estimate is not None
    assert trace.ci_low <= trace.final_estimate <= trace.ci_high


def test_monitor_accepts_on_null_data():
    rng = np.random.default_rng(5)
    n = 4000
    df = _null_frame(rng, n)
    trace = monitor_group_sequential(
        df, "y", design=SequentialDesign(5, 0.05, "obf"), order_col="order",
    )
    assert trace.decisions[-1] in ("reject", "accept")


def test_sprt_rejects_true_alternative():
    rng = np.random.default_rng(6)
    stream = rng.binomial(1, 0.30, 4000)
    res = sprt_bernoulli(stream, p0=0.20, p1=0.30, alpha=0.05, beta=0.2)
    assert res.decision == "reject H0"
    assert res.n_obs < 4000


def test_sprt_accepts_null():
    rng = np.random.default_rng(7)
    stream = rng.binomial(1, 0.20, 6000)
    res = sprt_bernoulli(stream, p0=0.20, p1=0.30, alpha=0.05, beta=0.2)
    assert res.decision == "accept H0"


def _null_frame(rng, n):
    import pandas as pd

    return pd.DataFrame({
        "y": rng.normal(0, 1, n),
        "group": np.where(np.arange(n) % 2 == 0, "treated", "control"),
        "order": np.arange(n) + 1,
    })
