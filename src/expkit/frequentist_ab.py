"""Frequentist A/B testing.

Everything here is implemented from scratch on top of numpy/scipy primitives
(only distribution CDF/PPF functions come from ``scipy.stats``):

* Welch's two-sample t-test with Satterthwaite degrees of freedom;
* chi-square test on 2x2 conversion tables;
* confidence intervals and (post-hoc) effect sizes;
* sample-size planning for means and proportions.

The methods assume a **randomized** assignment; when applied to a
quasi-experimental dataset they silently inherit selection bias — one of the
core messages of the toolkit (see the comparison module).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "ABResult",
    "welch_ttest",
    "chi2_conversion",
    "run_ab_test",
    "sample_size_two_means",
    "sample_size_two_proportions",
    "cohens_d",
]


@dataclass
class ABResult:
    """Result of a frequentist A/B analysis of a continuous outcome."""

    outcome: str
    n_control: int
    n_treated: int
    mean_control: float
    mean_treated: float
    diff: float  # treated - control
    se_diff: float
    ci_low: float
    ci_high: float
    t_stat: float
    df_welch: float
    p_value: float
    alpha: float
    significant: bool
    lift_pct: Optional[float] = None  # back-transformed lift if log outcome
    detail: dict = field(default_factory=dict)

    def summary_row(self) -> dict:
        return {
            "method": "Frequentist A/B (Welch)",
            "estimate_log": self.diff,
            "se": self.se_diff,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "n": self.n_control + self.n_treated,
            "significant": self.significant,
            "lift_pct": self.lift_pct,
        }


def welch_ttest(
    x: np.ndarray, y: np.ndarray, alpha: float = 0.05
) -> dict:
    """Welch's t-test computed from first principles.

    Returns
    -------
    dict with n1, n2, mean1, mean2, diff (mean1 - mean2), se, df, t, p,
    ci_low, ci_high (confidence interval of the difference).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = x.size, y.size
    m1, m2 = x.mean(), y.mean()
    v1, v2 = x.var(ddof=1), y.var(ddof=1)

    se = np.sqrt(v1 / n1 + v2 / n2)
    # Satterthwaite (Welch--Satterthwaite) degrees of freedom
    df = (v1 / n1 + v2 / n2) ** 2 / (
        (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    )
    diff = m1 - m2
    t_stat = diff / se
    p_value = 2.0 * stats.t.sf(abs(t_stat), df)
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df)
    ci_low, ci_high = diff - t_crit * se, diff + t_crit * se

    return {
        "n1": n1, "n2": n2,
        "mean1": m1, "mean2": m2,
        "diff": diff, "se": se, "df": df,
        "t": t_stat, "p": p_value,
        "ci_low": ci_low, "ci_high": ci_high,
        "alpha": alpha,
    }


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Pooled Cohen's d effect size."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pooled = np.sqrt(((x.size - 1) * x.var(ddof=1) + (y.size - 1) * y.var(ddof=1)) / (x.size + y.size - 2))
    return (x.mean() - y.mean()) / pooled


def chi2_conversion(
    conv_a: int, n_a: int, conv_b: int, n_b: int, alpha: float = 0.05
) -> dict:
    """Chi-square test on a 2x2 conversion table, computed from scratch.

    Also returns the difference in conversion rates with a Wald CI.
    """
    table = np.array([[conv_a, n_a - conv_a], [conv_b, n_b - conv_b]], dtype=float)
    n = table.sum()
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    expected = row_sums @ col_sums / n
    mask = expected > 0
    chi2 = float(((table - expected) ** 2 / np.where(mask, expected, 1.0))[mask].sum())
    p_value = stats.chi2.sf(chi2, 1)

    p1, p2 = conv_a / n_a, conv_b / n_b
    diff = p2 - p1  # treated - control (b is treated by convention here)
    se = np.sqrt(p1 * (1 - p1) / n_a + p2 * (1 - p2) / n_b)
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "conv_a": conv_a, "n_a": n_a, "conv_b": conv_b, "n_b": n_b,
        "rate_a": p1, "rate_b": p2,
        "diff": diff, "se": se,
        "ci_low": diff - z * se, "ci_high": diff + z * se,
        "chi2": chi2, "p": p_value, "alpha": alpha,
        "significant": p_value < alpha,
    }


def run_ab_test(
    df: pd.DataFrame,
    outcome_col: str,
    group_col: str = "group",
    treated_value: str = "treated",
    control_value: str = "control",
    log_transform: bool = False,
    alpha: float = 0.05,
) -> ABResult:
    """Run a frequentist A/B test on a user-level frame.

    Parameters
    ----------
    df : pd.DataFrame
        User-level frame with an outcome column and a group column.
    outcome_col : str
        Column with the outcome (if ``log_transform``, it is log-transformed
        here, so pass raw revenue).
    log_transform : bool
        Analyze ``log(outcome)``; ``lift_pct`` is then ``exp(diff) - 1``.

    Notes
    -----
    This is a *naive* comparison: it assumes the group assignment is a fair
    coin flip. On a quasi-experimental dataset the estimate is biased — see
    ``expkit.compare``.
    """
    x = df.loc[df[group_col] == control_value, outcome_col].to_numpy(dtype=float)
    y = df.loc[df[group_col] == treated_value, outcome_col].to_numpy(dtype=float)
    if log_transform:
        x = np.log(x)
        y = np.log(y)

    res = welch_ttest(y, x, alpha=alpha)  # treated - control
    lift_pct = (np.exp(res["diff"]) - 1.0) * 100.0 if log_transform else None
    return ABResult(
        outcome=outcome_col,
        n_control=int(res["n2"]),
        n_treated=int(res["n1"]),
        mean_control=res["mean2"],
        mean_treated=res["mean1"],
        diff=res["diff"],
        se_diff=res["se"],
        ci_low=res["ci_low"],
        ci_high=res["ci_high"],
        t_stat=res["t"],
        df_welch=res["df"],
        p_value=res["p"],
        alpha=alpha,
        significant=res["p"] < alpha,
        lift_pct=lift_pct,
        detail={"d": cohens_d(y, x), "log_transform": log_transform},
    )


def sample_size_two_means(
    effect_size: float, sigma: float, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0
) -> int:
    """Per-group sample size for a two-sample z/t test of a mean difference.

    ``n = (z_{1-a/2} + z_power)^2 * sigma^2 * (1 + 1/ratio) / effect^2``
    """
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    n1 = ((za + zb) ** 2 * sigma**2 * (1 + 1.0 / ratio)) / effect_size**2
    return int(np.ceil(n1))


def sample_size_two_proportions(
    p1: float, p2: float, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0
) -> int:
    """Per-group sample size for a difference in conversion rates (normal approx)."""
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    pbar = (p1 + ratio * p2) / (1 + ratio)
    n1 = (
        (za * np.sqrt((1 + 1 / ratio) * pbar * (1 - pbar))
         + zb * np.sqrt(p1 * (1 - p1) / ratio + p2 * (1 - p2))) ** 2
    ) / (p1 - p2) ** 2
    return int(np.ceil(n1))
