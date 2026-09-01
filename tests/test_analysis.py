"""End-to-end tests of the analysis orchestration."""

import json
import os

import pytest

from expkit.analysis import run_full_analysis, scenario_name
from expkit.compare import ComparisonFrame
from expkit.simulate import SimulationConfig


def test_run_full_analysis_produces_comparison(tmp_path):
    results = run_full_analysis(
        SimulationConfig(n_users=1500, seed=21),
        out_dir=str(tmp_path), n_sims=50, run_dowhy=False,
    )
    assert isinstance(results.comparison, ComparisonFrame)
    methods = [r.method for r in results.comparison.rows]
    assert "Frequentist A/B (naive)" in methods
    assert "Sequential (group-sequential)" in methods
    assert "Difference-in-differences" in methods
    assert "Propensity-score matching" in methods

    # artifacts written
    csvs = [p for p in os.listdir(tmp_path) if p.endswith(".csv")]
    jsons = [p for p in os.listdir(tmp_path) if p.endswith(".json")]
    assert len(csvs) == 2
    assert len(jsons) == 1
    payload = json.loads((tmp_path / jsons[0]).read_text())
    assert "truth" in payload and "comparison" in payload


def test_scenario_name():
    assert scenario_name(SimulationConfig()) == "quasi"
    assert scenario_name(SimulationConfig(randomized=True)) == "rct"


def test_did_beats_naive_in_quasi(tmp_path):
    results = run_full_analysis(
        SimulationConfig(n_users=2000, seed=22),
        out_dir=str(tmp_path), n_sims=50, run_dowhy=False,
    )
    df = results.comparison.to_frame()
    did_bias = abs(df.set_index("method").loc["Difference-in-differences", "bias_log"])
    ab_bias = abs(df.set_index("method").loc["Frequentist A/B (naive)", "bias_log"])
    assert did_bias < ab_bias


def test_sequential_stops_early_in_quasi(tmp_path):
    results = run_full_analysis(
        SimulationConfig(n_users=2000, seed=23),
        out_dir=str(tmp_path), n_sims=50, run_dowhy=False,
    )
    assert results.sequential_trace.decisions[-1] == "reject"
    assert results.sequential_trace.stop_look <= results.sequential_trace.design.n_looks
