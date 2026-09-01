"""Plotly figures and the self-contained HTML results dashboard.

``build_dashboard`` renders every analysis result into a single portable HTML
file (Plotly.js embedded, tabbed layout) that can be opened offline in any
browser. An optional live Dash app is available via :func:`dash_app`.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline as po
from plotly.subplots import make_subplots

from expkit.analysis import AnalysisResults

__all__ = ["build_dashboard", "dash_app"]

_COLOR_TREATED = "#d62728"
_COLOR_CONTROL = "#1f77b4"
_COLOR_TRUTH = "#2ca02c"
_COLOR_BOUND = "#7f7f7f"
_LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=60, r=30, t=50, b=50),
    font=dict(size=12),
)


# --------------------------------------------------------------------------
# individual figures
# --------------------------------------------------------------------------
def fig_weekly_trends(dataset) -> go.Figure:
    weekly = dataset.weekly
    n_pre = dataset.config.n_pre_weeks
    mean_by = weekly.groupby(["week", "group"])["revenue_log"].mean().unstack()
    fig = go.Figure()
    for g, color in [("treated", _COLOR_TREATED), ("control", _COLOR_CONTROL)]:
        fig.add_trace(go.Scatter(
            x=mean_by.index, y=mean_by[g], mode="lines+markers",
            name=g, line=dict(color=color, width=2.5),
        ))
    fig.add_vline(x=n_pre + 0.5, line_dash="dash", line_color="gray",
                  annotation_text="campaign launch", annotation_position="top right")
    fig.update_layout(
        **_LAYOUT,
        title="Weekly mean log-revenue by group (parallel-trends view)",
        xaxis_title="week", yaxis_title="mean log revenue",
    )
    return fig


def fig_revenue_box(dataset) -> go.Figure:
    users = dataset.user_level()
    fig = go.Figure()
    for g, color in [("treated", _COLOR_TREATED), ("control", _COLOR_CONTROL)]:
        y = users.loc[users["group"] == g, "post_mean_log"]
        fig.add_trace(go.Box(y=y, name=g, marker_color=color, boxmean=True))
    fig.update_layout(
        **_LAYOUT, title="Post-period mean log-revenue by group",
        yaxis_title="mean log revenue (post)",
    )
    return fig


def fig_ab_forest(ab) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[ab.diff], y=["A/B estimate"],
        error_x=dict(type="data", symmetric=True,
                     array=[ab.ci_high - ab.diff], arrayminus=[ab.diff - ab.ci_low]),
        mode="markers+text", marker=dict(size=12, color=_COLOR_TREATED),
        text=[f"{ab.diff:+.3f}  (lift {ab.lift_pct:+.1f}%)"], textposition="top center",
        name="Welch t-test",
    ))
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    fig.update_layout(
        **_LAYOUT, title=f"Frequentist A/B: log-revenue difference "
        f"(p={ab.p_value:.4f}, {'significant' if ab.significant else 'not significant'})",
        xaxis_title="treated - control (log revenue)",
    )
    return fig


def fig_conversion(ab_conv: dict) -> go.Figure:
    rates = [ab_conv["rate_a"], ab_conv["rate_b"]]
    fig = go.Figure(go.Bar(
        x=["control", "treated"], y=rates,
        error_y=dict(type="data", array=[
            1.96 * np.sqrt(r * (1 - r) / n) for r, n in
            [(ab_conv["rate_a"], ab_conv["n_a"]), (ab_conv["rate_b"], ab_conv["n_b"])]
        ]),
        marker_color=[_COLOR_CONTROL, _COLOR_TREATED],
    ))
    fig.update_layout(
        **_LAYOUT, title=f"Conversion rates (chi-square p={ab_conv['p']:.4f})",
        yaxis_title="conversion rate",
    )
    return fig


def fig_seq_boundaries(trace) -> go.Figure:
    fig = go.Figure()
    looks = np.arange(1, trace.design.n_looks + 1)
    fig.add_trace(go.Scatter(
        x=looks, y=trace.boundaries, mode="lines+markers", name="+ boundary",
        line=dict(color=_COLOR_BOUND, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=looks, y=-trace.boundaries, mode="lines+markers", name="- boundary",
        line=dict(color=_COLOR_BOUND, dash="dash"), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=trace.look, y=trace.z_stats, mode="lines+markers", name="observed |Z| path",
        line=dict(color=_COLOR_TREATED, width=3), marker=dict(size=9),
    ))
    if trace.stop_look is not None:
        fig.add_vline(x=trace.stop_look, line_dash="dot", line_color=_COLOR_TREATED,
                      annotation_text=f"stop at look {trace.stop_look}",
                      annotation_position="top right")
    fig.update_layout(
        **_LAYOUT,
        title=f"Group-sequential monitoring ({trace.design.boundary.upper()}, "
              f"{trace.design.n_looks} looks) — final decision: {trace.decisions[-1]}",
        xaxis_title="look", yaxis_title="Z statistic",
    )
    return fig


def fig_type1(type1: dict) -> go.Figure:
    labels = {"fixed": "Naive peeking<br>(fixed z every look)", "obf": "O'Brien-Fleming", "pocock": "Pocock"}
    fig = go.Figure(go.Bar(
        x=[labels[k] for k in ["fixed", "obf", "pocock"]],
        y=[type1[k] for k in ["fixed", "obf", "pocock"]],
        marker_color=[_COLOR_TREATED, _COLOR_TRUTH, _COLOR_BOUND],
        text=[f"{type1[k]:.3f}" for k in ["fixed", "obf", "pocock"]], textposition="outside",
    ))
    fig.add_hline(y=0.05, line_dash="dot", line_color="gray", annotation_text="target alpha = 0.05")
    fig.update_layout(
        **_LAYOUT, title="False-positive rate under the null (5 looks, alpha=0.05)",
        yaxis_title="rejection rate",
    )
    return fig


def fig_power(power: dict) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["O'Brien-Fleming group-sequential"], y=[power["rejection_rate"]],
        marker_color=[_COLOR_TRUTH],
        text=[f"{power['rejection_rate']:.1%}"], textposition="outside",
    ))
    fig.update_layout(
        **_LAYOUT,
        title=f"Power under the true effect (reject {power['rejection_rate']:.1%}, "
              f"E[stopping look] = {power['expected_stopping_look']:.2f})",
        yaxis_title="rejection rate",
    )
    return fig


def fig_sprt(sprt) -> go.Figure:
    fig = go.Figure()
    path = sprt.path
    fig.add_trace(go.Scatter(
        x=np.arange(1, len(path) + 1), y=path, mode="lines", name="log-LR path",
        line=dict(color=_COLOR_TREATED, width=2.5),
    ))
    fig.add_hline(y=sprt.boundaries["A"], line_dash="dash", line_color=_COLOR_TRUTH,
                  annotation_text="reject H0 (A)")
    fig.add_hline(y=sprt.boundaries["B"], line_dash="dash", line_color=_COLOR_CONTROL,
                  annotation_text="accept H0 (B)")
    fig.update_layout(
        **_LAYOUT,
        title=f"Wald SPRT on treated-arm conversions — decision: {sprt.decision} "
              f"(n={sprt.n_obs})",
        xaxis_title="observation", yaxis_title="log likelihood ratio",
    )
    return fig


def fig_did(dataset, did) -> go.Figure:
    n_pre = dataset.config.n_pre_weeks
    weekly = dataset.weekly
    mean_by = weekly.groupby(["week", "group"])["revenue_log"].mean().unstack()
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "Pre/post means by group (DiD = gap difference)",
        "Pre-period placebo DiDs vs. week 1",
    ), column_widths=[0.62, 0.38])
    for g, color in [("treated", _COLOR_TREATED), ("control", _COLOR_CONTROL)]:
        fig.add_trace(go.Scatter(
            x=mean_by.index, y=mean_by[g], mode="lines+markers", name=g,
            line=dict(color=color, width=2.5),
        ), row=1, col=1)
    fig.add_vline(x=n_pre + 0.5, line_dash="dash", line_color="gray", row=1, col=1)

    placebo = did.placebo_estimates
    if placebo.size:
        weeks = np.arange(2, n_pre + 1)
        fig.add_trace(go.Bar(
            x=weeks, y=placebo, marker_color=_COLOR_CONTROL,
            name="placebo DiD",
        ), row=1, col=2)
        fig.add_hline(y=0, line_dash="dot", line_color="gray", row=1, col=2)
    fig.update_layout(
        **_LAYOUT,
        title=f"Difference-in-differences: est {did.estimate_log:+.3f} "
              f"(95% CI [{did.ci_low:+.3f}, {did.ci_high:+.3f}], p={did.p_value:.4f}); "
              f"placebo max |DiD| = {did.placebo_max_abs:.3f}, joint p = {did.placebo_p:.3f}",
    )
    return fig


def fig_ps_overlap(psm) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=psm.ps_control, name="control", opacity=0.6, marker_color=_COLOR_CONTROL,
        nbinsx=50,
    ))
    fig.add_trace(go.Histogram(
        x=psm.ps_treated, name="treated", opacity=0.6, marker_color=_COLOR_TREATED,
        nbinsx=50,
    ))
    fig.update_layout(
        barmode="overlay", **_LAYOUT,
        title="Propensity-score overlap (before matching)",
        xaxis_title="propensity score P(exposed | covariates)",
        yaxis_title="count",
    )
    return fig


def fig_love_plot(psm) -> go.Figure:
    before = psm.smd_before.set_index("covariate")["smd"]
    after = psm.smd_after.set_index("covariate")["smd"]
    covs = list(before.index)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=covs, x=before.values, orientation="h", name="before matching",
        marker_color=_COLOR_TREATED, opacity=0.75,
    ))
    fig.add_trace(go.Bar(
        y=covs, x=after.values, orientation="h", name="after matching",
        marker_color=_COLOR_TRUTH, opacity=0.9,
    ))
    fig.add_vline(x=0, line_color="gray", line_width=1)
    fig.add_vline(x=0.1, line_dash="dot", line_color="gray",
                  annotation_text="|SMD| = 0.1 rule of thumb")
    fig.add_vline(x=-0.1, line_dash="dot", line_color="gray")
    fig.update_layout(
        barmode="group", **_LAYOUT,
        title="Covariate balance (standardized mean differences)",
        xaxis_title="SMD (treated - control) / pooled SD",
    )
    return fig


def fig_comparison_forest(comparison) -> go.Figure:
    colors = [
        _COLOR_TRUTH if r.ci_covers(comparison.truth_log) else _COLOR_TREATED
        for r in comparison.rows
    ]
    fig = go.Figure()
    for i, r in enumerate(comparison.rows):
        if r.has_ci:
            fig.add_trace(go.Scatter(
                x=[r.ci_low, r.ci_high], y=[r.method, r.method], mode="lines",
                line=dict(color="gray", width=5), showlegend=False, hoverinfo="skip",
            ))
    fig.add_trace(go.Scatter(
        x=[r.estimate_log for r in comparison.rows],
        y=[r.method for r in comparison.rows],
        mode="markers", marker=dict(size=12, color=colors),
        name="estimate",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.add_vline(x=comparison.truth_log, line_dash="dash", line_color=_COLOR_TRUTH, line_width=3,
                  annotation_text=f"true log-ATE = {comparison.truth_log:+.3f}",
                  annotation_position="top left")
    fig.add_vline(x=0, line_dash="dot", line_color="gray")
    fig.update_layout(
        **_LAYOUT,
        title="All methods, same target: log-scale ATT with 95% CIs (green = CI covers truth)",
        xaxis_title="estimate (log revenue)", yaxis_title="",
        height=max(320, 60 * len(comparison.rows)),
    )
    return fig


def fig_comparison_table(comparison) -> go.Figure:
    df = comparison.to_frame()
    header = ["method", "estimate (log)", "lift %", "95% CI low", "95% CI high",
              "p-value", "significant", "CI covers truth", "bias (log)"]
    rows = []
    for _, row in df.iterrows():
        rows.append([
            row["method"],
            f"{row['estimate_log']:+.3f}",
            f"{row['lift_pct']:+.1f}",
            "-" if pd.isna(row["ci_low"]) else f"{row['ci_low']:+.3f}",
            "-" if pd.isna(row["ci_high"]) else f"{row['ci_high']:+.3f}",
            "-" if pd.isna(row["p_value"]) else f"{row['p_value']:.4f}",
            "-" if row["significant"] is None else ("yes" if row["significant"] else "no"),
            "-" if row["ci_covers_truth"] is None else ("yes" if row["ci_covers_truth"] else "no"),
            f"{row['bias_log']:+.3f}",
        ])
    fig = go.Figure(go.Table(
        header=dict(values=header, fill_color="#0969da", font=dict(color="white"),
                    align="left", height=32),
        cells=dict(values=list(zip(*rows)), align="left", height=28),
    ))
    fig.update_layout(**_LAYOUT, title="Comparison table")
    return fig


# --------------------------------------------------------------------------
# dashboard assembly
# --------------------------------------------------------------------------
def _fig_html(fig: go.Figure, div_id: str) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id)


def _text_card(title: str, body: str) -> str:
    return f'<div class="card"><h3>{title}</h3><div class="narrative">{body}</div></div>'


def _fig_card(title: str, html: str) -> str:
    return f'<div class="card"><h3>{title}</h3>{html}</div>'


def build_dashboard(results: AnalysisResults, out_path: str, title: Optional[str] = None) -> str:
    """Render the full analysis into a self-contained HTML dashboard."""
    ds = results.dataset
    cfg = ds.config
    scenario_label = "Randomized RCT" if cfg.randomized else "Quasi-experimental (targeted rollout)"

    overview_text = (
        f"<p><b>Scenario:</b> {scenario_label} — {ds.n_users:,} users, "
        f"{cfg.n_pre_weeks} pre + {cfg.n_post_weeks} post weeks.</p>"
        f"<p><b>Ground truth:</b> log-ATE = <b>{cfg.log_ate:+.3f}</b> "
        f"(revenue lift <b>{cfg.lift_pct():+.1f}%</b>); common post-period shock "
        f"{cfg.post_shock:+.2f}; exposure rate {ds.truth['exposure_rate']:.1%}.</p>"
        f"<p><b>Confounders:</b> {', '.join(ds.observed_covariates)} (observed) + one "
        f"<i>hidden, time-invariant</i> confounder (unobservable to all estimators; "
        f"only DiD can absorb it).</p>"
    )

    ab_text = (
        f"<p>n = {results.ab.n_control:,} control / {results.ab.n_treated:,} treated. "
        f"Mean log-revenue: control {results.ab.mean_control:.3f}, treated {results.ab.mean_treated:.3f}.</p>"
        f"<p>Difference <b>{results.ab.diff:+.3f}</b> (95% CI "
        f"[{results.ab.ci_low:+.3f}, {results.ab.ci_high:+.3f}]), "
        f"p = {results.ab.p_value:.4f} — "
        f"{'<b>significant</b>' if results.ab.significant else 'not significant'}. "
        f"Back-transformed lift: <b>{results.ab.lift_pct:+.1f}%</b>.</p>"
        f"<p class='warn'>This comparison assumes randomization. On a quasi-experimental "
        f"dataset it mixes the true effect with selection bias and the common time shock.</p>"
    )

    seq_text = (
        f"<p>Monitoring stopped at look <b>{results.sequential_trace.stop_look}</b> of "
        f"{results.sequential_trace.design.n_looks} with decision "
        f"<b>{results.sequential_trace.decisions[-1]}</b>. "
        f"Final estimate at stop: <b>{results.sequential_trace.final_estimate:+.3f}</b> "
        f"(95% CI [{results.sequential_trace.ci_low:+.3f}, {results.sequential_trace.ci_high:+.3f}]).</p>"
        f"<p>Sequential testing controls the <i>overall</i> type-I error despite peeking: "
        f"under the null, naive peeking rejects "
        f"<b>{results.type1['fixed']:.1%}</b> of the time vs. "
        f"<b>{results.type1['obf']:.1%}</b> (OBF) / <b>{results.type1['pocock']:.1%}</b> (Pocock) "
        f"at the nominal 5%.</p>"
    )

    did_text = (
        f"<p>DiD estimate <b>{results.did.estimate_log:+.3f}</b> "
        f"(95% CI [{results.did.ci_low:+.3f}, {results.did.ci_high:+.3f}]), "
        f"p = {results.did.p_value:.4f}.</p>"
        f"<p>Parallel-trends diagnostic: max |placebo DiD| = "
        f"<b>{results.did.placebo_max_abs:.3f}</b>, joint F-test p = "
        f"<b>{results.did.placebo_p:.3f}</b> "
        f"({'' if results.did.parallel_trends_ok else 'NOT '}consistent with parallel trends).</p>"
    )

    psm_text = (
        f"<p>Matched <b>{results.psm.n_treated_matched:,}</b> of "
        f"{results.psm.n_treated:,} treated users (dropped {results.psm.n_treated_dropped:,} "
        f"off common support); {results.psm.n_control_matched:,} distinct controls used.</p>"
        f"<p>ATT <b>{results.psm.att_log:+.3f}</b> (95% CI "
        f"[{results.psm.ci_low:+.3f}, {results.psm.ci_high:+.3f}]).</p>"
        f"<p>Balance: max |SMD| {results.psm.max_abs_smd_before:.3f} → "
        f"<b>{results.psm.max_abs_smd_after:.3f}</b> after matching.</p>"
    )

    dowhy_text = ""
    if results.dowhy_lin is not None:
        dowhy_text += (
            f"<p>DoWhy backdoor (OLS): <b>{results.dowhy_lin.estimate_log:+.3f}</b> "
            f"(95% CI [{results.dowhy_lin.ci_low:+.3f}, {results.dowhy_lin.ci_high:+.3f}]).</p>"
        )
    if results.dowhy_psm is not None:
        dowhy_text += (
            f"<p>DoWhy backdoor (PSM): <b>{results.dowhy_psm.estimate_log:+.3f}</b> "
            f"(95% CI [{results.dowhy_psm.ci_low:+.3f}, {results.dowhy_psm.ci_high:+.3f}]).</p>"
        )

    narrative = results.comparison.narrative().replace("\n", "<br>")

    tabs = [
        ("overview", "Overview", [
            _text_card("Scenario & ground truth", overview_text),
            _fig_card("Weekly log-revenue by group", _fig_html(fig_weekly_trends(ds), "f-trends")),
            _fig_card("Post-period distribution", _fig_html(fig_revenue_box(ds), "f-box")),
        ]),
        ("ab", "A/B testing", [
            _text_card("Frequentist A/B result", ab_text),
            _fig_card("Estimate and confidence interval", _fig_html(fig_ab_forest(results.ab), "f-ab")),
            _fig_card("Conversion rates (chi-square)", _fig_html(fig_conversion(results.ab_conv), "f-conv")),
        ]),
        ("seq", "Sequential testing", [
            _text_card("Group-sequential monitoring", seq_text),
            _fig_card("Boundaries and observed path", _fig_html(fig_seq_boundaries(results.sequential_trace), "f-seq")),
            _fig_card("Type-I error under null peeking", _fig_html(fig_type1(results.type1), "f-type1")),
            _fig_card("Power under the true effect", _fig_html(fig_power(results.power), "f-power")),
            _fig_card("Wald SPRT on conversions", _fig_html(fig_sprt(results.sprt), "f-sprt")),
        ]),
        ("did", "Difference-in-differences", [
            _text_card("DiD estimate & parallel-trends diagnostics", did_text),
            _fig_card("Trends and placebo DiDs", _fig_html(fig_did(ds, results.did), "f-did")),
        ]),
        ("psm", "Propensity-score matching", [
            _text_card("PSM result & balance", psm_text),
            _fig_card("Propensity-score overlap", _fig_html(fig_ps_overlap(results.psm), "f-ps")),
            _fig_card("Love plot: balance before vs. after", _fig_html(fig_love_plot(results.psm), "f-love")),
        ]),
        ("cmp", "Comparison", [
            _text_card("Where the methods agree and disagree", narrative),
            _fig_card("Forest plot vs. ground truth", _fig_html(fig_comparison_forest(results.comparison), "f-forest")),
            _fig_card("", _fig_html(fig_comparison_table(results.comparison), "f-table")),
        ] + ([_text_card("DoWhy cross-check", dowhy_text)] if dowhy_text else [])),
    ]

    tab_buttons = "\n".join(
        f'<button class="tab-btn" id="btn-{tid}" onclick="showTab(\'{tid}\')">{label}</button>'
        for tid, label, _ in tabs
    )
    panels = []
    for tid, label, cards in tabs:
        cards_html = "\n".join(cards)
        panels.append(f'<div class="tab-panel" id="panel-{tid}">{cards_html}</div>')
    panels_html = "\n".join(panels)

    html = _PAGE_TEMPLATE.format(
        title=title or f"expkit experiment report — {scenario_label}",
        scenario=scenario_label,
        tab_buttons=tab_buttons,
        panels=panels_html,
        plotly_js=po.get_plotlyjs(),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(html)
    return out_path


_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       margin: 0; background: #f6f8fa; color: #1f2328; }}
header {{ background: #0969da; color: #fff; padding: 18px 28px; }}
header h1 {{ margin: 0; font-size: 22px; }}
header p {{ margin: 4px 0 0; opacity: .9; font-size: 13px; }}
main {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
.tabs {{ display: flex; gap: 6px; flex-wrap: wrap; margin: 18px 0; }}
.tab-btn {{ padding: 9px 16px; border: 1px solid #d0d7de; background: #fff; border-radius: 8px;
           cursor: pointer; font-size: 14px; color: #1f2328; }}
.tab-btn:hover {{ background: #eef1f4; }}
.tab-btn.active {{ background: #0969da; color: #fff; border-color: #0969da; }}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; }}
.card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 12px; padding: 18px;
        margin-bottom: 18px; }}
.card h3 {{ margin: 0 0 10px; font-size: 16px; color: #0969da; }}
.narrative {{ font-size: 14px; line-height: 1.55; }}
.narrative .warn {{ color: #b35900; }}
footer {{ text-align: center; color: #8c959f; font-size: 12px; padding: 24px; }}
</style>
<script>
function showTab(id) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('panel-' + id).classList.add('active');
  document.getElementById('btn-' + id).classList.add('active');
  window.dispatchEvent(new Event('resize'));
}}
window.onload = function() {{ showTab('overview'); }};
</script>
</head>
<body>
<header>
  <h1>{title}</h1>
  <p>expkit — from-scratch experimentation &amp; causal-inference toolkit &middot; generated by the
     end-to-end analysis pipeline</p>
</header>
<main>
  <div class="tabs">{tab_buttons}</div>
  {panels}
</main>
<footer>expkit &middot; all estimates target the log-scale ATT; lift % = exp(estimate) - 1</footer>
<script>{plotly_js}</script>
</body>
</html>
"""


# --------------------------------------------------------------------------
# optional live Dash app
# --------------------------------------------------------------------------
def dash_app(results: AnalysisResults):
    """Build a Dash app serving the same figures (requires ``dash``)."""
    import dash
    from dash import dcc, html as dh

    app = dash.Dash(__name__)
    fig_by_tab = {
        "Overview": [fig_weekly_trends(results.dataset), fig_revenue_box(results.dataset)],
        "A/B testing": [fig_ab_forest(results.ab), fig_conversion(results.ab_conv)],
        "Sequential": [fig_seq_boundaries(results.sequential_trace), fig_type1(results.type1),
                       fig_power(results.power), fig_sprt(results.sprt)],
        "DiD": [fig_did(results.dataset, results.did)],
        "PSM": [fig_ps_overlap(results.psm), fig_love_plot(results.psm)],
        "Comparison": [fig_comparison_forest(results.comparison), fig_comparison_table(results.comparison)],
    }
    app.layout = dh.Div([
        dh.H1(f"expkit dashboard — {results.scenario}"),
        dcc.Tabs(id="tabs", value=list(fig_by_tab)[0], children=[
            dcc.Tab(label=label, value=label) for label in fig_by_tab
        ]),
        dh.Div(id="content"),
    ])

    @app.callback(dash.Output("content", "children"), dash.Input("tabs", "value"))
    def _render(tab):
        return [dcc.Graph(figure=fig) for fig in fig_by_tab.get(tab, [])]

    return app
