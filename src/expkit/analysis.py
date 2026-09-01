"""End-to-end analysis orchestration.

Runs the full pipeline for one simulated scenario:

1. simulate the experiment (known ground truth);
2. frequentist A/B test on the post period (naive comparison);
3. group-sequential monitoring + type-I-error study + SPRT;
4. difference-in-differences (+ parallel-trends diagnostics);
5. propensity-score matching (+ balance diagnostics);
6. DoWhy backdoor cross-checks;
7. comparison frame and agreement summary;
8. persist CSV/JSON artifacts and render the Plotly dashboard.

Everything the dashboard needs is bundled into :class:`AnalysisResults`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from expkit.compare import ComparisonFrame, MethodResult
from expkit.did import DiDResult, did_2x2, parallel_trends_check
from expkit.dowhy_crosscheck import DoWhyResult, dowhy_backdoor
from expkit.frequentist_ab import ABResult, chi2_conversion, run_ab_test
from expkit.psm import PSMResult, estimate_att
from expkit.sequential import (
    SPRTResult,
    SequentialDesign,
    SequentialTrace,
    monitor_group_sequential,
    power_study,
    sprt_bernoulli,
    type1_error_study,
)
from expkit.simulate import ExperimentDataset, SimulationConfig, simulate_marketing_experiment

__all__ = ["AnalysisResults", "run_full_analysis", "scenario_name"]


@dataclass
class AnalysisResults:
    """All results of one full analysis run."""

    scenario: str
    dataset: ExperimentDataset
    ab: ABResult
    ab_conv: dict
    sequential_trace: SequentialTrace
    type1: dict
    power: dict
    sprt: SPRTResult
    sprt_context: dict
    did: DiDResult
    trends: dict
    psm: PSMResult
    dowhy_lin: Optional[DoWhyResult]
    dowhy_psm: Optional[DoWhyResult]
    comparison: ComparisonFrame
    output_dir: str
    extras: dict = field(default_factory=dict)

    def save(self, out_dir: str) -> dict:
        """Persist CSV/JSON artifacts; returns paths written."""
        os.makedirs(out_dir, exist_ok=True)
        paths = {}
        comp = self.comparison.to_frame()
        comp_path = os.path.join(out_dir, f"comparison_{self.scenario}.csv")
        comp.to_csv(comp_path, index=False)
        paths["comparison_csv"] = comp_path

        smd = self.psm.smd_before.merge(self.psm.smd_after, on="covariate", suffixes=("_before", "_after"))
        smd_path = os.path.join(out_dir, f"balance_{self.scenario}.csv")
        smd.to_csv(smd_path, index=False)
        paths["balance_csv"] = smd_path

        payload = {
            "scenario": self.scenario,
            "truth": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                      for k, v in self.dataset.truth.items() if k != "p_exposed"},
            "comparison": comp.to_dict(orient="records"),
            "type1_error_rates": self.type1,
            "sequential_power": self.power,
            "sprt": {"decision": self.sprt.decision, "n_obs": self.sprt.n_obs},
            "did": {"estimate_log": self.did.estimate_log, "se": self.did.se,
                    "p": self.did.p_value, "placebo_max_abs": self.did.placebo_max_abs,
                    "placebo_p": self.did.placebo_p},
            "psm": {"att_log": self.psm.att_log, "n_matched": self.psm.n_treated_matched,
                    "max_smd_before": self.psm.max_abs_smd_before,
                    "max_smd_after": self.psm.max_abs_smd_after},
        }
        json_path = os.path.join(out_dir, f"results_{self.scenario}.json")
        with open(json_path, "w") as fh:
            json.dump(payload, fh, indent=2, default=str)
        paths["json"] = json_path
        return paths


def scenario_name(config: SimulationConfig) -> str:
    return "rct" if config.randomized else "quasi"


def run_full_analysis(
    config: Optional[SimulationConfig] = None,
    out_dir: str = "results",
    n_sims: int = 800,
    seed: Optional[int] = None,
    run_dowhy: bool = True,
) -> AnalysisResults:
    """Run the complete pipeline for one scenario and persist artifacts."""
    cfg = config or SimulationConfig()
    if seed is not None:
        cfg.seed = seed
    dataset = simulate_marketing_experiment(cfg)
    users = dataset.user_level()  # observed covariates only (no hidden confounder)
    scenario = scenario_name(cfg)

    # ---- 1. frequentist A/B (naive, on the post period) ----------------------
    ab = run_ab_test(users, "post_mean_rev", log_transform=True)
    users["post_converted"] = (users["post_conv_rate"] > 0).astype(int)
    n_conv_t = int(users.loc[users["exposed"] == 1, "post_converted"].sum())
    n_t = int((users["exposed"] == 1).sum())
    n_conv_c = int(users.loc[users["exposed"] == 0, "post_converted"].sum())
    n_c = int((users["exposed"] == 0).sum())
    ab_conv = chi2_conversion(n_conv_c, n_c, n_conv_t, n_t)

    # ---- 2. sequential testing ------------------------------------------------
    seq_design = SequentialDesign(n_looks=5, alpha=0.05, boundary="obf")
    trace = monitor_group_sequential(
        users, "post_mean_rev", log_transform=True, design=seq_design
    )
    type1 = type1_error_study(n_sims=n_sims, seed=cfg.seed + 1)
    power = power_study(effect=cfg.log_ate, n_sims=n_sims, seed=cfg.seed + 2)

    # SPRT: treated-arm conversion stream vs. control baseline
    conv_control = float(users.loc[users["exposed"] == 0, "post_conv_rate"].mean())
    delta = 0.03
    stream = users.sort_values("enroll_order")["post_converted"].to_numpy()
    # stream of *treated* users' conversions, in arrival order
    treated_stream = (
        users.sort_values("enroll_order").loc[users["exposed"] == 1, "post_converted"].to_numpy()
    )
    sprt = sprt_bernoulli(treated_stream, p0=conv_control, p1=min(conv_control + delta, 0.99))
    sprt_context = {"control_rate": conv_control, "h1_delta": delta}

    # ---- 3. difference-in-differences ------------------------------------------
    did = did_2x2(users)
    trends = parallel_trends_check(dataset.weekly, cfg.n_pre_weeks)
    did.placebo_estimates = trends["placebo_estimates"]
    did.placebo_max_abs = trends["placebo_max_abs"]
    did.placebo_p = trends["p_value"]
    did.parallel_trends_ok = trends["parallel_trends_ok"]

    # ---- 4. propensity-score matching -------------------------------------------
    psm = estimate_att(users, outcome_col="post_mean_log")

    # ---- 5. DoWhy cross-check ----------------------------------------------------
    dowhy_lin = dowhy_backdoor(users, method="backdoor.linear_regression") if run_dowhy else None
    dowhy_psm = (
        dowhy_backdoor(users, method="backdoor.propensity_score_matching") if run_dowhy else None
    )

    # ---- 6. comparison ------------------------------------------------------------
    rows: list[MethodResult] = [
        MethodResult(
            method="Frequentist A/B (naive)",
            estimate_log=ab.diff, se=ab.se_diff, ci_low=ab.ci_low, ci_high=ab.ci_high,
            p_value=ab.p_value, n=ab.n_control + ab.n_treated, significant=ab.significant,
            detail={"note": "assumes randomization; biased under selection"},
        ),
        MethodResult(
            method="Sequential (group-sequential)",
            estimate_log=trace.final_estimate, se=None, ci_low=trace.ci_low, ci_high=trace.ci_high,
            p_value=None, n=int(trace.n_accumulated[-1]),
            significant=(trace.decisions[-1] == "reject"),
            detail={"stop_look": trace.stop_look, "note": "same comparison as A/B, with valid error control"},
        ),
        MethodResult(
            method="Difference-in-differences",
            estimate_log=did.estimate_log, se=did.se, ci_low=did.ci_low, ci_high=did.ci_high,
            p_value=did.p_value, n=did.n_units, significant=did.p_value < did.alpha,
            detail={"placebo_p": did.placebo_p, "note": "robust to time-invariant confounding"},
        ),
        MethodResult(
            method="Propensity-score matching",
            estimate_log=psm.att_log, se=psm.se, ci_low=psm.ci_low, ci_high=psm.ci_high,
            p_value=None, n=psm.n_treated_matched, significant=None,
            detail={"max_smd_after": psm.max_abs_smd_after, "note": "removes observed confounding only"},
        ),
    ]
    if dowhy_lin is not None:
        rows.append(
            MethodResult(
                method="DoWhy backdoor (OLS)",
                estimate_log=dowhy_lin.estimate_log, se=dowhy_lin.se,
                ci_low=dowhy_lin.ci_low, ci_high=dowhy_lin.ci_high,
                p_value=None, n=dowhy_lin.n, significant=None,
                detail={"note": "independent reference implementation"},
            )
        )
    if dowhy_psm is not None:
        rows.append(
            MethodResult(
                method="DoWhy backdoor (PSM)",
                estimate_log=dowhy_psm.estimate_log, se=dowhy_psm.se,
                ci_low=dowhy_psm.ci_low, ci_high=dowhy_psm.ci_high,
                p_value=None, n=dowhy_psm.n, significant=None,
                detail={"note": "DoWhy's own propensity-score matching"},
            )
        )
    comparison = ComparisonFrame(truth_log=cfg.log_ate, rows=rows)

    results = AnalysisResults(
        scenario=scenario,
        dataset=dataset,
        ab=ab,
        ab_conv=ab_conv,
        sequential_trace=trace,
        type1=type1,
        power=power,
        sprt=sprt,
        sprt_context=sprt_context,
        did=did,
        trends=trends,
        psm=psm,
        dowhy_lin=dowhy_lin,
        dowhy_psm=dowhy_psm,
        comparison=comparison,
        output_dir=out_dir,
    )
    results.save(out_dir)
    return results


def print_summary(results: AnalysisResults) -> None:
    """Print a compact text summary of one analysis run."""
    cfg = results.dataset.config
    print("=" * 78)
    print("SCENARIO:", cfg.describe())
    print("=" * 78)
    comp = results.comparison.to_frame()
    cols = ["method", "estimate_log", "lift_pct", "ci_low", "ci_high", "significant", "ci_covers_truth"]
    display = comp[cols].copy()
    display["estimate_log"] = display["estimate_log"].round(3)
    display["lift_pct"] = display["lift_pct"].round(1)
    display["ci_low"] = display["ci_low"].round(3)
    display["ci_high"] = display["ci_high"].round(3)
    print(display.to_string(index=False))
    print()
    print(results.comparison.narrative())
    print()
    print(f"Sequential: stopped at look {results.sequential_trace.stop_look} "
          f"of {results.sequential_trace.design.n_looks} "
          f"(final est {results.sequential_trace.final_estimate:+.3f}).")
    print(f"Type-I error under null: naive peeking {results.type1['fixed']:.3f}, "
          f"OBF {results.type1['obf']:.3f}, Pocock {results.type1['pocock']:.3f} (target 0.05).")
    print(f"DiD parallel-trends placebo: max |placebo| {results.did.placebo_max_abs:.3f}, "
          f"joint p = {results.did.placebo_p:.3f}.")
    print(f"PSM balance: max |SMD| before {results.psm.max_abs_smd_before:.3f} -> "
          f"after {results.psm.max_abs_smd_after:.3f}.")
