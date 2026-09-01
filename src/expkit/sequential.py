"""Sequential testing: group-sequential alpha spending, SPRT, error studies.

The centerpiece is a from-scratch implementation of **group-sequential**
monitoring: a fixed sample is split into ``K`` looks, and a boundary is derived
for each look so that the *overall* type-I error equals ``alpha`` even though we
peek at the accumulating data. Boundaries are computed numerically with the
classic Armitage density recursion on a grid (the null distribution of the
Brownian-motion statistic restricted to the continuation region), so no
precomputed tables are needed.

Two spending functions are implemented:

* **O'Brien--Fleming (obf)** — very conservative early boundaries that only
  loosen near the end; recommended when stopping very early is unlikely.
* **Pocock (pocock)** — constant boundaries; stops earlier on average at the
  price of a larger final boundary.

``type1_error_study`` demonstrates the whole point: naive peeking at a fixed
critical value inflates the false-positive rate, while the spending-function
boundaries hold it at ``alpha``. ``sprt_bernoulli`` implements the classic Wald
sequential probability ratio test for a Bernoulli (conversion) stream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "SequentialDesign",
    "SequentialTrace",
    "SPRTResult",
    "spending_function",
    "compute_z_boundaries",
    "monitor_group_sequential",
    "sprt_bernoulli",
    "type1_error_study",
    "power_study",
]

_GRID_B = 8.0          # half-width of the integration grid (in BM units)
_GRID_N = 12001        # grid points
_BISECT_ITERS = 35


@dataclass
class SequentialDesign:
    """Group-sequential design parameters."""

    n_looks: int
    alpha: float = 0.05
    boundary: str = "obf"  # "obf" | "pocock" | "fixed"
    information_fractions: Optional[np.ndarray] = None  # default 1..K / K


def spending_function(t: float, alpha: float, method: str = "obf") -> float:
    """Cumulative type-I error spent by information fraction ``t`` in (0, 1]."""
    if method == "obf":
        # O'Brien-Fleming spending function
        return 2.0 - 2.0 * stats.norm.cdf(stats.norm.ppf(1 - alpha / 2.0) / np.sqrt(t))
    if method == "pocock":
        return alpha * np.log(1.0 + (np.e - 1.0) * t)
    if method == "linear":
        return alpha * t
    raise ValueError(f"unknown spending method: {method}")


def _info_fractions(design: SequentialDesign) -> np.ndarray:
    if design.information_fractions is not None:
        t = np.asarray(design.information_fractions, dtype=float)
        if t.size != design.n_looks:
            raise ValueError("information_fractions must have n_looks entries")
        return t
    return np.arange(1, design.n_looks + 1) / design.n_looks


def _null_rejection_probs(boundaries_w: np.ndarray, t: np.ndarray) -> np.ndarray:
    """P(reject at look k | null) for W-scale boundaries, via grid recursion.

    The statistic W(t_k) ~ N(0, t_k) has independent increments; at look k the
    test rejects when |W(t_k)| >= boundaries_w[k]. The recursion carries the
    density of W(t_k) restricted to the continuation region and convolves it
    with the increment density.
    """
    h = 2.0 * _GRID_B / (_GRID_N - 1)
    w = np.linspace(-_GRID_B, _GRID_B, _GRID_N)
    q = stats.norm.pdf(w, scale=np.sqrt(t[0]))
    q = np.where(np.abs(w) <= boundaries_w[0], q, 0.0)
    surv_prev = np.trapezoid(q, w)
    rej = np.zeros(len(t))
    rej[0] = 1.0 - surv_prev
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        kernel = stats.norm.pdf(w, scale=np.sqrt(dt)) * h
        q = np.convolve(q, kernel, mode="same")
        q = np.where(np.abs(w) <= boundaries_w[k], q, 0.0)
        surv = np.trapezoid(q, w)
        rej[k] = surv_prev - surv
        surv_prev = surv
    return rej


@lru_cache(maxsize=32)
def _boundaries_cached(n_looks: int, alpha: float, boundary: str, t_tuple: tuple) -> np.ndarray:
    """Compute Z boundaries for the design (cached; expensive grid recursion)."""
    design = SequentialDesign(n_looks=n_looks, alpha=alpha, boundary=boundary,
                              information_fractions=np.asarray(t_tuple))
    return compute_z_boundaries_uncached(design)


def compute_z_boundaries(design: SequentialDesign) -> np.ndarray:
    """Z-scale group-sequential boundaries for the design.

    Returns one boundary per look, on the scale of the (approximately) standard
    normal test statistic ``Z_k``. For ``boundary="fixed"`` this is simply the
    naive ``z_{1-alpha/2}`` repeated at every look (peeking, error-inflating).
    """
    t = _info_fractions(design)
    if design.boundary == "fixed":
        return np.full(design.n_looks, stats.norm.ppf(1 - design.alpha / 2.0))
    return _boundaries_cached(design.n_looks, design.alpha, design.boundary, tuple(t))


def compute_z_boundaries_uncached(design: SequentialDesign) -> np.ndarray:
    """Uncached implementation (see :func:`compute_z_boundaries`)."""
    t = _info_fractions(design)
    K = design.n_looks
    if design.boundary == "fixed":
        return np.full(K, stats.norm.ppf(1 - design.alpha / 2.0))

    b_w = np.zeros(K)
    for k in range(K):
        target = spending_function(t[k], design.alpha, design.boundary)
        lo, hi = 0.01, 12.0
        for _ in range(_BISECT_ITERS):
            mid = 0.5 * (lo + hi)
            b_w[k] = mid
            achieved = _null_rejection_probs(b_w[: k + 1], t[: k + 1]).sum()
            if achieved < target:
                hi = mid  # boundary too high -> too little rejection
            else:
                lo = mid
        b_w[k] = 0.5 * (lo + hi)
    # convert W-scale boundaries to Z-scale: Z_k = W(t_k) / sqrt(t_k)
    return b_w / np.sqrt(t)


@dataclass
class SequentialTrace:
    """Trace of a monitored group-sequential experiment."""

    design: SequentialDesign
    look: np.ndarray
    info_fraction: np.ndarray
    n_accumulated: np.ndarray
    z_stats: np.ndarray
    boundaries: np.ndarray
    decisions: list
    stop_look: Optional[int]
    final_estimate: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    final_lift_pct: Optional[float]
    log_transform: bool = False


def monitor_group_sequential(
    df: pd.DataFrame,
    outcome_col: str,
    group_col: str = "group",
    design: Optional[SequentialDesign] = None,
    order_col: str = "enroll_order",
    treated_value: str = "treated",
    control_value: str = "control",
    log_transform: bool = False,
    alpha: float = 0.05,
) -> SequentialTrace:
    """Monitor a group-sequential A/B test on user-level data.

    Users are processed in ``order_col`` (enrollment) order; at look ``k`` the
    first ``ceil(n * k / K)`` users are analyzed with a Welch t-test, and the
    resulting t-statistic is compared against the design's Z boundary.

    Returns a :class:`SequentialTrace` with the full path and the final
    estimate at the stopping look.
    """
    design = design or SequentialDesign(n_looks=5, alpha=alpha, boundary="obf")
    df = df.sort_values(order_col).reset_index(drop=True)
    n = len(df)
    K = design.n_looks
    t = _info_fractions(design)
    z_bounds = compute_z_boundaries(design)
    cutoffs = np.maximum(1, np.round(n * t).astype(int))

    looks, zs, ns, decisions = [], [], [], []
    stop_look, final = None, None
    ci_low = ci_high = lift = None
    log_transform = bool(log_transform)

    for k in range(K):
        sub = df.iloc[: cutoffs[k]]
        x = sub.loc[sub[group_col] == control_value, outcome_col].to_numpy(dtype=float)
        y = sub.loc[sub[group_col] == treated_value, outcome_col].to_numpy(dtype=float)
        if log_transform:
            x, y = np.log(x), np.log(y)
        res = _welch_z(y, x)
        z = res["t"]
        looks.append(k + 1)
        ns.append(len(sub))
        zs.append(z)
        if abs(z) >= z_bounds[k]:
            decisions.append("reject")
            stop_look = k + 1
            final = res["diff"]
            ci_low, ci_high = res["ci_low"], res["ci_high"]
            lift = (np.exp(final) - 1.0) * 100.0 if log_transform else None
            break
        if k == K - 1:
            decisions.append("accept")
            stop_look = K
            final = res["diff"]
            ci_low, ci_high = res["ci_low"], res["ci_high"]
            lift = (np.exp(final) - 1.0) * 100.0 if log_transform else None
            break
        decisions.append("continue")

    return SequentialTrace(
        design=design,
        look=np.asarray(looks),
        info_fraction=t[: len(looks)],
        n_accumulated=np.asarray(ns),
        z_stats=np.asarray(zs),
        boundaries=z_bounds,
        decisions=decisions,
        stop_look=stop_look,
        final_estimate=final,
        ci_low=ci_low,
        ci_high=ci_high,
        final_lift_pct=lift,
        log_transform=log_transform,
    )


def _welch_z(y: np.ndarray, x: np.ndarray, alpha: float = 0.05) -> dict:
    """Small wrapper of the Welch machinery returning t, diff, CI."""
    from expkit.frequentist_ab import welch_ttest

    return welch_ttest(y, x, alpha=alpha)


@dataclass
class SPRTResult:
    """Wald sequential probability ratio test result for a Bernoulli stream."""

    p0: float
    p1: float
    alpha: float
    beta: float
    n_obs: int
    log_likelihood_ratio: float
    decision: str  # "reject H0" | "accept H0" | "continue"
    boundaries: dict
    path: np.ndarray = field(default_factory=lambda: np.array([]))


def sprt_bernoulli(
    observations: np.ndarray,
    p0: float,
    p1: float,
    alpha: float = 0.05,
    beta: float = 0.2,
    max_n: Optional[int] = None,
) -> SPRTResult:
    """Sequential probability ratio test for H0: p=p0 vs H1: p=p1.

    ``observations`` is a 0/1 Bernoulli stream (e.g. per-user conversions in
    arrival order). Wald boundaries: A = log((1-beta)/alpha), B = log(beta/(1-alpha)).
    """
    obs = np.asarray(observations, dtype=float)
    if max_n is None:
        max_n = obs.size
    A = np.log((1.0 - beta) / alpha)
    B = np.log(beta / (1.0 - alpha))
    # clamp probabilities away from the boundaries to keep LLRs finite
    eps = 1e-6
    p0 = min(max(p0, eps), 1.0 - eps)
    p1 = min(max(p1, eps), 1.0 - eps)
    log_lr0 = np.log(p1 / p0)
    log_lr1 = np.log((1.0 - p1) / (1.0 - p0))

    llr = 0.0
    path = []
    decision = "continue"
    n_used = 0
    for k in range(min(max_n, obs.size)):
        llr += log_lr0 if obs[k] else log_lr1
        path.append(llr)
        n_used = k + 1
        if llr >= A:
            decision = "reject H0"
            break
        if llr <= B:
            decision = "accept H0"
            break
    return SPRTResult(
        p0=p0, p1=p1, alpha=alpha, beta=beta,
        n_obs=n_used, log_likelihood_ratio=llr,
        decision=decision, boundaries={"A": A, "B": B},
        path=np.asarray(path),
    )


def type1_error_study(
    n_sims: int = 1200,
    n_total: int = 2000,
    n_looks: int = 5,
    alpha: float = 0.05,
    seed: int = 123,
) -> dict:
    """False-positive rates under the null for three monitoring policies.

    Returns dict with the rejection rates for "fixed" (naive peeking),
    "obf" and "pocock" group-sequential boundaries. The fixed policy should
    inflate the rate well above ``alpha``; the sequential ones should hold it
    near ``alpha``.
    """
    rng = np.random.default_rng(seed)
    half = n_total // 2
    t = np.arange(1, n_looks + 1) / n_looks
    # per-arm sample size at each look (total n_total*t_k users, half per arm)
    cutoffs = np.maximum(1, np.round(half * t).astype(int))
    z_fixed = np.full(n_looks, stats.norm.ppf(1 - alpha / 2.0))
    z_obf = compute_z_boundaries(SequentialDesign(n_looks, alpha, "obf"))
    z_poc = compute_z_boundaries(SequentialDesign(n_looks, alpha, "pocock"))

    rej = {"fixed": 0, "obf": 0, "pocock": 0}
    for _ in range(n_sims):
        a = rng.normal(0.0, 1.0, half)
        b = rng.normal(0.0, 1.0, half)
        ca, cb = np.cumsum(a), np.cumsum(b)
        hit = {"fixed": False, "obf": False, "pocock": False}
        for i, cut in enumerate(cutoffs):
            ma, mb = ca[cut - 1] / cut, cb[cut - 1] / cut
            va, vb = a[:cut].var(ddof=1), b[:cut].var(ddof=1)
            se = np.sqrt(va / cut + vb / cut)
            z = (ma - mb) / se
            if not hit["fixed"] and abs(z) >= z_fixed[i]:
                hit["fixed"] = True
            if not hit["obf"] and abs(z) >= z_obf[i]:
                hit["obf"] = True
            if not hit["pocock"] and abs(z) >= z_poc[i]:
                hit["pocock"] = True
        for k in hit:
            rej[k] += int(hit[k])
    n = float(n_sims)
    return {k: v / n for k, v in rej.items()}


def power_study(
    effect: float,
    n_sims: int = 1200,
    n_total: int = 2000,
    n_looks: int = 5,
    alpha: float = 0.05,
    seed: int = 7,
    boundary: str = "obf",
) -> dict:
    """Rejection rate + expected stopping look under a true effect (power study)."""
    rng = np.random.default_rng(seed)
    half = n_total // 2
    t = np.arange(1, n_looks + 1) / n_looks
    cutoffs = np.maximum(1, np.round(half * t).astype(int))
    z_bounds = compute_z_boundaries(SequentialDesign(n_looks, alpha, boundary))

    rej = 0
    stop_looks = []
    for _ in range(n_sims):
        a = rng.normal(0.0, 1.0, half)
        b = rng.normal(effect, 1.0, half)
        ca, cb = np.cumsum(a), np.cumsum(b)
        stopped = False
        for i, cut in enumerate(cutoffs):
            ma, mb = ca[cut - 1] / cut, cb[cut - 1] / cut
            va, vb = a[:cut].var(ddof=1), b[:cut].var(ddof=1)
            se = np.sqrt(va / cut + vb / cut)
            z = (ma - mb) / se
            if abs(z) >= z_bounds[i]:
                rej += 1
                stop_looks.append(i + 1)
                stopped = True
                break
        if not stopped:
            stop_looks.append(n_looks)
    return {
        "rejection_rate": rej / n_sims,
        "expected_stopping_look": float(np.mean(stop_looks)),
        "boundary": boundary,
    }
