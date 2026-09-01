"""Tests for the visualization / dashboard modules."""

import os

import plotly.graph_objects as go
import pytest

from expkit.analysis import run_full_analysis
from expkit.simulate import SimulationConfig
from expkit.viz import (
    build_dashboard,
    fig_ab_forest,
    fig_comparison_forest,
    fig_did,
    fig_love_plot,
    fig_ps_overlap,
    fig_revenue_box,
    fig_seq_boundaries,
    fig_type1,
    fig_weekly_trends,
)


@pytest.fixture(scope="module")
def small_results(tmp_path_factory):
    out = tmp_path_factory.mktemp("e2e")
    return run_full_analysis(
        SimulationConfig(n_users=1200, seed=3),
        out_dir=str(out), n_sims=60, run_dowhy=False,
    )


def test_figures_are_plotly(small_results):
    r = small_results
    figs = [
        fig_weekly_trends(r.dataset),
        fig_revenue_box(r.dataset),
        fig_ab_forest(r.ab),
        fig_seq_boundaries(r.sequential_trace),
        fig_type1(r.type1),
        fig_did(r.dataset, r.did),
        fig_ps_overlap(r.psm),
        fig_love_plot(r.psm),
        fig_comparison_forest(r.comparison),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


def test_build_dashboard_writes_self_contained_html(small_results, tmp_path):
    out = tmp_path / "dash.html"
    build_dashboard(small_results, str(out))
    assert out.exists()
    size = out.stat().st_size
    assert size > 200_000  # plotly.js is embedded
    html = out.read_text()
    assert "showTab" in html
    assert 'class="tab-panel"' in html
    assert "ground truth" in html.lower()


def test_dashboard_contains_all_tabs(small_results, tmp_path):
    out = tmp_path / "dash2.html"
    build_dashboard(small_results, str(out))
    html = out.read_text()
    for label in ["Overview", "A/B testing", "Sequential testing",
                  "Difference-in-differences", "Propensity-score matching", "Comparison"]:
        assert label in html
