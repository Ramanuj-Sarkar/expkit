"""Tests for the comparison frame."""

import numpy as np
import pytest

from expkit.compare import ComparisonFrame, MethodResult


def _frame():
    return ComparisonFrame(
        truth_log=0.18,
        rows=[
            MethodResult("DiD", 0.17, se=0.01, ci_low=0.145, ci_high=0.195,
                         p_value=0.001, n=8000, significant=True),
            MethodResult("A/B naive", 0.56, se=0.02, ci_low=0.52, ci_high=0.60,
                         p_value=1e-9, n=8000, significant=True),
            MethodResult("PSM", 0.21, se=0.01, ci_low=0.19, ci_high=0.23,
                         p_value=None, n=5000, significant=None),
        ],
    )


def test_to_frame_columns():
    df = _frame().to_frame()
    for col in ["method", "estimate_log", "lift_pct", "ci_low", "ci_high",
                "p_value", "n", "significant", "ci_covers_truth", "bias_log"]:
        assert col in df.columns


def test_ci_covers():
    f = _frame()
    assert f.rows[0].ci_covers(0.18) is True
    assert f.rows[1].ci_covers(0.18) is False
    assert f.rows[2].ci_covers(0.18) is False


def test_agreement_summary():
    s = _frame().agreement_summary()
    assert s["closest_to_truth"] == "DiD"
    assert s["all_signs_agree"] is True
    assert s["pairwise_ci_overlap"]["DiD | PSM"] is True
    assert s["pairwise_ci_overlap"]["DiD | A/B naive"] is False


def test_narrative_nonempty():
    text = _frame().narrative()
    assert "Ground truth" in text
    assert "DiD" in text


def test_method_result_lift():
    r = MethodResult("x", estimate_log=np.log(1.5))
    assert r.lift_pct == pytest.approx(50.0)
