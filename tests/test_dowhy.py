"""Tests for the DoWhy cross-check module."""

import pytest

from expkit.dowhy_crosscheck import available, dowhy_backdoor


@pytest.mark.skipif(not available(), reason="DoWhy not installed")
def test_dowhy_linear_regression(quasi_dataset):
    u = quasi_dataset.user_level()
    res = dowhy_backdoor(u, method="backdoor.linear_regression")
    assert res is not None
    # same adjustment set as PSM -> should be close to the truth
    assert abs(res.estimate_log - quasi_dataset.truth["log_ate"]) < 0.10
    assert res.ci_low < res.estimate_log < res.ci_high


@pytest.mark.skipif(not available(), reason="DoWhy not installed")
def test_dowhy_propensity_score_matching(quasi_dataset):
    u = quasi_dataset.user_level()
    res = dowhy_backdoor(u, method="backdoor.propensity_score_matching")
    assert res is not None
    assert abs(res.estimate_log - quasi_dataset.truth["log_ate"]) < 0.12


def test_dowhy_returns_none_without_package(monkeypatch, quasi_dataset):
    import builtins

    import expkit.dowhy_crosscheck as mod

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "dowhy":
            raise ImportError("simulated missing dowhy")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert mod.dowhy_backdoor(quasi_dataset.user_level()) is None
