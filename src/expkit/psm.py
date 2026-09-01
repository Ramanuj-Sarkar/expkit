"""Propensity-score matching (PSM).

From-scratch implementation of the classic pipeline:

1. estimate the propensity score ``P(exposed | covariates)`` with a logistic
   regression (statsmodels ``Logit``);
2. restrict to the **common support** (drop treated users with no comparable
   control);
3. match each treated user to the nearest control within a **caliper** on the
   propensity score (1:1 nearest-neighbour, with replacement);
4. estimate the ATT as the mean outcome difference over matched pairs, with a
   paired bootstrap for the standard error and confidence interval;
5. report **balance** diagnostics: standardized mean differences (SMD) of every
   covariate before and after matching (the "love plot" data).

PSM removes bias from *observed* confounders. It cannot remove bias from
unobserved confounders — the hidden-confounder scenario in this toolkit is
exactly where PSM and DiD legitimately disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

from expkit.simulate import OBSERVED_COVARIATES

__all__ = [
    "PSMResult",
    "fit_propensity",
    "common_support_mask",
    "nearest_neighbor_match",
    "estimate_att",
    "standardized_mean_differences",
]


@dataclass
class PSMResult:
    """Result of a propensity-score matching analysis."""

    att_log: float
    se: float
    ci_low: float
    ci_high: float
    n_treated: int
    n_treated_matched: int
    n_treated_dropped: int
    n_control: int
    n_control_matched: int
    caliper: float
    k: int
    n_boot: int
    smd_before: pd.DataFrame
    smd_after: pd.DataFrame
    max_abs_smd_before: float
    max_abs_smd_after: float
    ps_treated: np.ndarray = field(default_factory=lambda: np.array([]))
    ps_control: np.ndarray = field(default_factory=lambda: np.array([]))
    method: str = "PSM (NN 1:1, caliper, common support)"

    @property
    def lift_pct(self) -> float:
        return (np.exp(self.att_log) - 1.0) * 100.0


def fit_propensity(
    df: pd.DataFrame, treatment_col: str = "exposed", covariates=None
):
    """Fit a logistic propensity model; return (propensity scores, fitted model)."""
    covariates = list(covariates or OBSERVED_COVARIATES)
    X = sm.add_constant(df[covariates])
    model = sm.Logit(df[treatment_col].astype(float), X).fit(disp=0)
    ps = model.predict(X).to_numpy()
    return ps, model


def common_support_mask(ps_t: np.ndarray, ps_c: np.ndarray) -> np.ndarray:
    """Boolean mask: treated units whose propensity lies within the control range."""
    lo, hi = ps_c.min(), ps_c.max()
    return (ps_t >= lo) & (ps_t <= hi)


def nearest_neighbor_match(
    ps_t: np.ndarray, ps_c: np.ndarray, caliper: float = 0.05, k: int = 1
) -> np.ndarray:
    """1:k nearest-neighbour matching on the propensity score with a caliper.

    Returns an array of control indices (into ``ps_c``) of the same length as
    ``ps_t``; entries are -1 when no control lies within the caliper. Matching
    is with replacement.
    """
    order = np.argsort(ps_c)
    sorted_c = ps_c[order]
    matches = np.full(len(ps_t), -1, dtype=int)
    for i, ps in enumerate(ps_t):
        pos = np.searchsorted(sorted_c, ps)
        best, best_d = -1, np.inf
        for cand in (pos - 1, pos):
            if 0 <= cand < len(sorted_c):
                d = abs(sorted_c[cand] - ps)
                if d <= caliper and d < best_d:
                    best, best_d = order[cand], d
        matches[i] = best
    return matches


def _weighted_mean_var(x: np.ndarray, w: np.ndarray):
    wsum = w.sum()
    mean = (x * w).sum() / wsum
    var = (w * (x - mean) ** 2).sum() / (wsum - 1.0)
    return mean, var


def standardized_mean_differences(
    df: pd.DataFrame, covariates, treatment_col: str = "exposed", weights=None
) -> pd.DataFrame:
    """SMD per covariate: (mean_t - mean_c) / pooled_sd, optionally weighted."""
    t = df[treatment_col].to_numpy(float) == 1
    rows = []
    for cov in covariates:
        x = df[cov].to_numpy(float)
        if weights is None:
            mt, mc = x[t].mean(), x[~t].mean()
            vt, vc = x[t].var(ddof=1), x[~t].var(ddof=1)
            smd = (mt - mc) / np.sqrt((vt + vc) / 2.0)
        else:
            wt = weights[t]
            wc = weights[~t]
            mt, vt = _weighted_mean_var(x[t], wt)
            mc, vc = _weighted_mean_var(x[~t], wc)
            smd = (mt - mc) / np.sqrt((vt + vc) / 2.0)
        rows.append({"covariate": cov, "smd": smd})
    return pd.DataFrame(rows)


def estimate_att(
    users: pd.DataFrame,
    outcome_col: str = "post_mean_log",
    treatment_col: str = "exposed",
    covariates=None,
    caliper: float = 0.05,
    k: int = 1,
    n_boot: int = 500,
    seed: int = 11,
) -> PSMResult:
    """Propensity-score matching ATT estimate on a user-level frame.

    ``outcome_col`` should be the (log-scale) post-period outcome. Matching is
    1:k nearest neighbour on the propensity score within ``caliper`` and the
    common support. The SE/CI come from a paired bootstrap over treated units
    and their matched controls.
    """
    covariates = list(covariates or OBSERVED_COVARIATES)
    ps, _model = fit_propensity(users, treatment_col, covariates)

    t_mask = users[treatment_col].to_numpy(float) == 1
    ps_t, ps_c = ps[t_mask], ps[~t_mask]
    support = common_support_mask(ps_t, ps_c)
    matches = nearest_neighbor_match(ps_t[support], ps_c, caliper=caliper, k=k)

    t_idx = np.where(t_mask)[0][support]
    c_idx = np.where(~t_mask)[0]
    kept = matches >= 0
    t_kept, m_idx = t_idx[kept], matches[kept]

    y_t = users.iloc[t_kept][outcome_col].to_numpy(float)
    y_c = users.iloc[c_idx[m_idx]][outcome_col].to_numpy(float)
    diffs = y_t - y_c
    att = float(diffs.mean())

    rng = np.random.default_rng(seed)
    boot = np.array(
        [diffs[rng.integers(0, len(diffs), size=len(diffs))].mean() for _ in range(n_boot)]
    )
    se = float(boot.std(ddof=1))
    ci_low, ci_high = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    # balance diagnostics ------------------------------------------------------
    smd_before = standardized_mean_differences(users, covariates, treatment_col)
    control_weights = np.zeros(len(users))
    control_weights[t_mask] = 1.0  # each treated user counts once
    # np.add.at: repeated indices must accumulate (plain `+=` drops duplicates)
    np.add.at(control_weights, c_idx[m_idx], 1.0)
    smd_after = standardized_mean_differences(users, covariates, treatment_col, weights=control_weights)

    return PSMResult(
        att_log=att,
        se=se,
        ci_low=ci_low,
        ci_high=ci_high,
        n_treated=int(t_mask.sum()),
        n_treated_matched=int(t_kept.size),
        n_treated_dropped=int(t_mask.sum() - t_kept.size),
        n_control=int((~t_mask).sum()),
        n_control_matched=int(np.unique(m_idx).size),
        caliper=caliper,
        k=k,
        n_boot=n_boot,
        smd_before=smd_before,
        smd_after=smd_after,
        max_abs_smd_before=float(smd_before["smd"].abs().max()),
        max_abs_smd_after=float(smd_after["smd"].abs().max()),
        ps_treated=ps_t,
        ps_control=ps_c,
    )
