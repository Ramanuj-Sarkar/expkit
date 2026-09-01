"""Difference-in-differences (DiD).

Two complementary pieces:

* :func:`did_2x2` — the classic before/after, treated/control estimator with a
  regression implementation (unit-clustered robust standard errors) via
  statsmodels. The regression form also returns the interaction coefficient,
  which is exactly the DiD estimate.
* :func:`parallel_trends_check` — the key identifying-assumption diagnostic:
  a placebo DiD *within the pre-period* (does one group already trend away from
  the other before the campaign?) plus a joint F-test on pre-period
  group x week interactions.

DiD identifies the ATT under the **parallel-trends assumption** and is robust
to time-invariant confounding — observed or unobserved — which is exactly the
bias that breaks a naive A/B comparison on a quasi-experimental dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

__all__ = ["DiDResult", "did_2x2", "parallel_trends_check"]


@dataclass
class DiDResult:
    """Result of a 2x2 difference-in-differences analysis (log-scale outcome)."""

    estimate_log: float
    se: float
    ci_low: float
    ci_high: float
    t_stat: float
    p_value: float
    n_units: int
    n_treated: int
    n_control: int
    method: str
    alpha: float
    # parallel-trends diagnostics
    placebo_estimates: np.ndarray
    placebo_max_abs: float
    placebo_p: float
    parallel_trends_ok: bool

    @property
    def lift_pct(self) -> float:
        return (np.exp(self.estimate_log) - 1.0) * 100.0


def _to_panel(users: pd.DataFrame, pre_col: str, post_col: str, exposed_col: str) -> pd.DataFrame:
    """Reshape user-level pre/post means into a 2-rows-per-user panel."""
    pre = users[["user_id", exposed_col, pre_col]].rename(columns={pre_col: "y"})
    post = users[["user_id", exposed_col, post_col]].rename(columns={post_col: "y"})
    pre["post"] = 0
    post["post"] = 1
    panel = pd.concat([pre, post], ignore_index=True)
    panel["treat"] = panel[exposed_col].astype(int)
    panel["treat_post"] = panel["treat"] * panel["post"]
    return panel


def did_2x2(
    users: pd.DataFrame,
    pre_col: str = "pre_mean_log",
    post_col: str = "post_mean_log",
    exposed_col: str = "exposed",
    alpha: float = 0.05,
) -> DiDResult:
    """Difference-in-differences ATT estimate with clustered standard errors.

    The point estimate is computed by hand as
    ``(T_post - T_pre) - (C_post - C_pre)``; the standard error comes from the
    equivalent unit-clustered regression ``y ~ treat + post + treat:post``,
    which is the standard way to get valid inference for DiD.

    ``pre_col``/``post_col`` should be on the log scale for the toolkit's
    multiplicative-outcome setup.
    """
    t_pre = users.loc[users[exposed_col] == 1, pre_col].mean()
    t_post = users.loc[users[exposed_col] == 1, post_col].mean()
    c_pre = users.loc[users[exposed_col] == 0, pre_col].mean()
    c_post = users.loc[users[exposed_col] == 0, post_col].mean()
    estimate = (t_post - t_pre) - (c_post - c_pre)

    panel = _to_panel(users, pre_col, post_col, exposed_col)
    X = sm.add_constant(panel[["treat", "post", "treat_post"]])
    model = sm.OLS(panel["y"], X)
    res = model.fit(cov_type="cluster", cov_kwds={"groups": panel["user_id"]})

    coef = float(res.params["treat_post"])
    se = float(res.bse["treat_post"])
    p = float(res.pvalues["treat_post"])
    ci = res.conf_int(alpha=alpha).loc["treat_post"]
    t_stat = coef / se

    return DiDResult(
        estimate_log=estimate,
        se=se,
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        t_stat=t_stat,
        p_value=p,
        n_units=int(users.shape[0]),
        n_treated=int((users[exposed_col] == 1).sum()),
        n_control=int((users[exposed_col] == 0).sum()),
        method="DiD 2x2 (clustered SE)",
        alpha=alpha,
        placebo_estimates=np.array([]),
        placebo_max_abs=np.nan,
        placebo_p=np.nan,
        parallel_trends_ok=np.nan,
    )


def parallel_trends_check(
    weekly: pd.DataFrame,
    n_pre_weeks: int,
    outcome_col: str = "revenue_log",
    group_col: str = "group",
    exposed_col: str = "exposed",
) -> dict:
    """Test the parallel-trends assumption inside the pre-period.

    Returns
    -------
    dict with
        ``placebo_estimates`` : per-pre-week placebo DiD vs. the first pre week
        ``placebo_max_abs``   : largest |placebo DiD| (want ~0)
        ``f_stat``, ``p_value`` : joint F-test that all pre-period
            group x week interactions are zero (the formal parallel-trends test)
    """
    pre = weekly[weekly["period"] == "pre"].copy()
    pre["week_c"] = pre["week"].astype("category")

    weeks = np.sort(pre["week"].unique())
    ref_week = weeks[0]
    other_weeks = [w for w in weeks if w != ref_week]

    # --- placebo DiDs (per week vs. reference week) ---------------------------
    means = pre.groupby([group_col, "week"])[outcome_col].mean().unstack()
    control = means.loc["control"] if "control" in means.index else means.loc[0]
    treated = means.loc["treated"] if "treated" in means.index else means.loc[1]
    placebo = np.array(
        [(treated[w] - treated[ref_week]) - (control[w] - control[ref_week]) for w in other_weeks]
    )

    # --- joint F-test on group x week interactions -----------------------------
    design_cols = [f"w{w}" for w in other_weeks]
    X_parts = [np.ones(len(pre)), pre[exposed_col].to_numpy(float)]
    for w in other_weeks:
        X_parts.append((pre["week"].to_numpy() == w).astype(float))
    for w in other_weeks:
        X_parts.append(
            ((pre[exposed_col].to_numpy(float) == 1) & (pre["week"].to_numpy() == w)).astype(float)
        )
    X = np.column_stack(X_parts)
    y = pre[outcome_col].to_numpy(float)
    res = sm.OLS(y, X).fit()

    interaction_idx = list(range(2 + len(other_weeks), 2 + 2 * len(other_weeks)))
    matrix = np.eye(X.shape[1])[interaction_idx]
    try:
        f_test = res.wald_test(matrix)
        f_stat = float(f_test.statistic)
        p_value = float(f_test.pvalue)
    except Exception:
        f_stat, p_value = np.nan, np.nan

    return {
        "placebo_estimates": placebo,
        "placebo_max_abs": float(np.max(np.abs(placebo))) if placebo.size else np.nan,
        "f_stat": f_stat,
        "p_value": p_value,
        "parallel_trends_ok": bool(p_value >= 0.05) if np.isfinite(p_value) else np.nan,
    }
