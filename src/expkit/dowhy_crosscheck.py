"""DoWhy-based backdoor adjustment as an independent cross-check.

DoWhy (https://github.com/py-why/dowhy) implements full causal inference from
a declared causal graph: identify the backdoor adjustment set, then estimate
the effect with plug-in estimators. Here it serves as an *independent*
reference implementation: given the same observed adjustment set as PSM, DoWhy
produces its own estimate, which we compare against our from-scratch PSM and
the other methods.

Two estimators are exposed:

* ``backdoor.linear_regression`` — outcome regression adjusting for the common
  causes;
* ``backdoor.propensity_score_matching`` — DoWhy's own PSM implementation.

If DoWhy is missing, the module degrades gracefully to ``None`` results so the
rest of the pipeline still runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from expkit.simulate import OBSERVED_COVARIATES

__all__ = ["DoWhyResult", "dowhy_backdoor", "available"]


@dataclass
class DoWhyResult:
    """DoWhy backdoor estimate (log-scale outcome)."""

    method_name: str
    estimate_log: float
    se: float
    ci_low: float
    ci_high: float
    n: int


def available() -> bool:
    try:
        import dowhy  # noqa: F401

        return True
    except Exception:
        return False


def dowhy_backdoor(
    users: pd.DataFrame,
    outcome_col: str = "post_mean_log",
    treatment_col: str = "exposed",
    common_causes=None,
    method: str = "backdoor.linear_regression",
    seed: int = 3,
) -> DoWhyResult | None:
    """Estimate the backdoor effect with DoWhy; None if unavailable/failing."""
    try:
        from dowhy import CausalModel
    except Exception:
        return None

    common_causes = list(common_causes or OBSERVED_COVARIATES)
    data = users[[treatment_col, outcome_col] + common_causes].copy()
    data[treatment_col] = data[treatment_col].astype(int)
    data = data.dropna()

    try:
        model = CausalModel(
            data=data, treatment=treatment_col, outcome=outcome_col, common_causes=common_causes
        )
        identified = model.identify_effect()
        est = model.estimate_effect(identified, method_name=method)
        value = float(est.value)
    except Exception:
        return None

    # Confidence intervals: prefer DoWhy's own method, fall back to a small
    # bootstrap of the same adjustment implemented locally. The number of
    # bootstrap simulations is bounded (DoWhy's default can be very slow).
    ci = None
    try:
        ci = np.asarray(est.get_confidence_intervals(num_simulations=300))
        if ci.size >= 2:
            ci = ci.reshape(-1)[:2]
    except Exception:
        ci = None
    if ci is None:
        ci = _bootstrap_ci(data, treatment_col, outcome_col, common_causes, method, seed)
    if ci is None:
        return DoWhyResult(method_name=method, estimate_log=value, se=np.nan,
                           ci_low=np.nan, ci_high=np.nan, n=len(data))

    se = (ci[1] - ci[0]) / (2.0 * 1.96)
    return DoWhyResult(
        method_name=method,
        estimate_log=value,
        se=se,
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        n=len(data),
    )


def _bootstrap_ci(
    data: pd.DataFrame, treatment_col: str, outcome_col: str, common_causes, method: str, seed: int
):
    """Small bootstrap CI mirroring the DoWhy point estimator (fallback only)."""
    try:
        import statsmodels.api as sm
    except Exception:
        return None

    rng = np.random.default_rng(seed)
    n = len(data)
    estimates = []
    for _ in range(200):
        idx = rng.integers(0, n, n)
        boot = data.iloc[idx]
        try:
            if method == "backdoor.linear_regression":
                X = sm.add_constant(boot[[treatment_col] + list(common_causes)])
                res = sm.OLS(boot[outcome_col], X).fit()
                estimates.append(float(res.params[treatment_col]))
            elif method == "backdoor.propensity_score_matching":
                from expkit.psm import estimate_att as _psm_att  # pragma: no cover

                r = _psm_att(boot, outcome_col=outcome_col, treatment_col=treatment_col,
                             covariates=common_causes, n_boot=50)
                estimates.append(r.att_log)
        except Exception:
            continue
    if len(estimates) < 100:
        return None
    return np.percentile(estimates, [2.5, 97.5])
