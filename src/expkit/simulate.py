"""Data-generating processes (DGP) for marketing experiments with known ground truth.

Design philosophy
-----------------
The world is generated on the **log scale**: weekly revenue per user is
log-normal, so the treatment effect is a multiplicative lift on revenue and an
additive constant on log-revenue. Every estimator in expkit therefore targets
the log-scale effect ``log_ate``; the revenue lift is ``exp(log_ate) - 1``.

The default design is deliberately *quasi-experimental* — the classic situation
in which the four methods disagree:

* rollout is **targeted**: exposure correlates with observed covariates
  (``engagement``, ``tenure_months``, ``prior_spend``) *and* with a hidden,
  time-invariant confounder (``hidden_confounder``) that no adjustment set
  includes;
* every user receives a common **post-period shock** (e.g. a holiday campaign),
  which a naive A/B comparison leaves uncontrolled but DiD differences away.

With ``randomized=True`` the exposure is independent of all covariates, giving
the clean RCT scenario in which all four methods agree.

The true effect is stored in ``ExperimentDataset.truth`` so every estimator can
be scored against the ground truth (bias, coverage, significance correctness).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

# Covariates the estimators are allowed to see (the "adjustment set").
OBSERVED_COVARIATES = ["engagement", "tenure_log", "prior_spend_log"]
# The hidden confounder is generated but never handed to any estimator.
HIDDEN_COVARIATE = "hidden_confounder"

_PERIODS = ("pre", "post")


@dataclass
class SimulationConfig:
    """Parameters of the simulated marketing experiment.

    Parameters
    ----------
    n_users : int
        Number of simulated users.
    n_pre_weeks, n_post_weeks : int
        Weeks observed before / after the campaign launch.
    seed : int
        Random seed (full reproducibility).
    log_ate : float
        True causal effect of exposure on log weekly revenue (the ATT).
    selection_intercept : float
        Intercept of the exposure-assignment logit.
    selection_beta : dict
        Logit coefficients of the *observed* covariates on exposure.
    hidden_selection_beta : float
        Coefficient of the hidden confounder on exposure.
    randomized : bool
        If True, exposure is assigned by fair coin-flip independent of
        everything (clean RCT scenario).
    outcome_intercept : float
        Intercept of the log-revenue outcome model.
    outcome_beta : dict
        Coefficients of the observed covariates on log revenue.
    hidden_outcome_beta : float
        Coefficient of the hidden confounder on log revenue.
    hidden_confounder_sd : float
        Standard deviation of the hidden confounder.
    outcome_noise_sd : float
        Idiosyncratic weekly noise on log revenue.
    post_shock : float
        Common post-period shock applied to all users (holiday campaign).
    group_trend_violation : float
        Extra post-period effect for the treated group *beyond* the causal
        effect — a parallel-trends violation (default 0, trends hold).
    conversion_threshold : float
        Weekly revenue above this counts as a conversion.
    """

    n_users: int = 8000
    n_pre_weeks: int = 6
    n_post_weeks: int = 6
    seed: int = 42

    log_ate: float = 0.18

    # --- exposure assignment (selection) model -------------------------------
    selection_intercept: float = -1.8
    selection_beta: Dict[str, float] = field(
        default_factory=lambda: {
            "engagement": 0.45,
            "tenure_months": 0.06,
            "prior_spend_log": 0.25,
        }
    )
    hidden_selection_beta: float = 0.5
    randomized: bool = False

    # --- outcome model -------------------------------------------------------
    outcome_intercept: float = 1.2
    outcome_beta: Dict[str, float] = field(
        default_factory=lambda: {
            "engagement": 0.30,
            "tenure_months": 0.05,
            "prior_spend_log": 0.20,
        }
    )
    hidden_outcome_beta: float = 0.4
    hidden_confounder_sd: float = 0.35
    outcome_noise_sd: float = 0.55

    # --- time structure ------------------------------------------------------
    post_shock: float = 0.25
    group_trend_violation: float = 0.0

    # --- outcome definition --------------------------------------------------
    conversion_threshold: float = 30.0  # weekly revenue above this counts as a conversion

    # ------------------------------------------------------------------ utils
    def lift_pct(self) -> float:
        """True revenue lift, in percent: ``(exp(log_ate) - 1) * 100``."""
        return (np.exp(self.log_ate) - 1.0) * 100.0

    def expected_exposure_rate(self) -> float:
        """Approximate share of exposed users under the selection model."""
        return 1.0 / (1.0 + np.exp(-self.selection_intercept))

    def describe(self) -> str:
        scenario = "RANDOMIZED RCT" if self.randomized else "QUASI-EXPERIMENTAL (targeted rollout)"
        return (
            f"scenario={scenario}, n={self.n_users}, "
            f"true log-ATE={self.log_ate:+.3f} (lift {self.lift_pct():.1f}%), "
            f"post shock={self.post_shock:+.2f}"
        )


@dataclass
class ExperimentDataset:
    """A simulated experiment: long (weekly) frame + user-level frame + truth."""

    config: SimulationConfig
    weekly: pd.DataFrame
    users: pd.DataFrame
    truth: Dict[str, float]

    # ------------------------------------------------------------------ utils
    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def observed_covariates(self) -> list[str]:
        return list(OBSERVED_COVARIATES)

    def user_level(self, include_hidden: bool = False) -> pd.DataFrame:
        """User-level frame with pre/post aggregates and covariates.

        ``hidden_confounder`` is included only if ``include_hidden=True`` (used
        for truth evaluation, never for estimation).
        """
        df = self.users.drop(columns=[HIDDEN_COVARIATE]) if not include_hidden else self.users
        return df.copy()


def _draw_covariates(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Draw observed covariates + the hidden confounder for ``n`` users."""
    engagement = np.clip(rng.normal(3.0, 1.0, n), 0.0, 10.0)
    tenure_months = np.exp(rng.normal(2.6, 0.55, n))
    prior_spend = np.exp(rng.normal(2.0, 0.85, n))
    return pd.DataFrame(
        {
            "engagement": engagement,
            "tenure_months": tenure_months,
            "tenure_log": np.log(tenure_months),
            "prior_spend": prior_spend,
            "prior_spend_log": np.log(prior_spend),
            HIDDEN_COVARIATE: rng.normal(0.0, 0.35, n),
        }
    )


def simulate_marketing_experiment(config: SimulationConfig | None = None) -> ExperimentDataset:
    """Simulate the marketing experiment described by ``config``.

    Returns
    -------
    ExperimentDataset
        ``.weekly`` : one row per user x week (12 weeks: 6 pre + 6 post).
        ``.users``  : one row per user with pre/post aggregates and covariates.
        ``.truth``  : ground-truth quantities for scoring estimators.
    """
    cfg = config or SimulationConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_users
    n_pre, n_post = cfg.n_pre_weeks, cfg.n_post_weeks
    n_weeks = n_pre + n_post

    cov = _draw_covariates(rng, n)
    hidden = cov[HIDDEN_COVARIATE].to_numpy()

    # ---- exposure assignment -------------------------------------------------
    if cfg.randomized:
        p_exposed = np.full(n, 0.5)
    else:
        logit = np.full(n, cfg.selection_intercept)
        for name, beta in cfg.selection_beta.items():
            logit = logit + beta * cov[name].to_numpy()
        logit = logit + cfg.hidden_selection_beta * hidden
        p_exposed = 1.0 / (1.0 + np.exp(-logit))
    exposed = rng.binomial(1, p_exposed).astype(int)

    # ---- potential outcomes on the log scale ---------------------------------
    # time effect: 0 during pre weeks, post_shock during post weeks (all users)
    time_effect = np.zeros(n_weeks)
    time_effect[n_pre:] = cfg.post_shock
    post_mask = np.zeros(n_weeks, dtype=bool)
    post_mask[n_pre:] = True

    baseline = np.full(n, cfg.outcome_intercept)
    for name, beta in cfg.outcome_beta.items():
        baseline = baseline + beta * cov[name].to_numpy()
    baseline = baseline + cfg.hidden_outcome_beta * hidden

    treated_post_effect = cfg.log_ate + cfg.group_trend_violation  # ATT (+ violation)
    weeks = np.arange(1, n_weeks + 1)

    rows = []
    user_ids = np.arange(n)
    for w, (te, is_post) in enumerate(zip(time_effect, post_mask)):
        eps = rng.normal(0.0, cfg.outcome_noise_sd, n)
        y_log = baseline + te + eps
        if is_post:
            y_log = y_log + treated_post_effect * exposed
        revenue = np.exp(y_log)
        rows.append(
            pd.DataFrame(
                {
                    "user_id": user_ids,
                    "week": np.full(n, weeks[w]),
                    "period": np.full(n, "post" if is_post else "pre"),
                    "exposed": exposed,
                    "group": np.where(exposed == 1, "treated", "control"),
                    "revenue": revenue,
                    "revenue_log": y_log,
                    "converted": (revenue > cfg.conversion_threshold).astype(int),
                }
            )
        )
    weekly = pd.concat(rows, ignore_index=True)
    for col in OBSERVED_COVARIATES + [HIDDEN_COVARIATE]:
        weekly[col] = weekly["user_id"].map(cov[col])  # broadcast per user

    # ---- user-level aggregates ------------------------------------------------
    users = _aggregate_users(weekly, cfg, exposed, p_exposed)

    truth = {
        "log_ate": cfg.log_ate,
        "lift_pct": cfg.lift_pct(),
        "post_shock": cfg.post_shock,
        "group_trend_violation": cfg.group_trend_violation,
        "exposure_rate": float(exposed.mean()),
        "p_exposed": p_exposed,
        "randomized": cfg.randomized,
        "n_users": n,
        "seed": cfg.seed,
    }
    return ExperimentDataset(config=cfg, weekly=weekly, users=users, truth=truth)


def _aggregate_users(
    weekly: pd.DataFrame, cfg: SimulationConfig, exposed: np.ndarray, p_exposed: np.ndarray
) -> pd.DataFrame:
    """Aggregate weekly rows to one row per user with pre/post means.

    Note: ``unstack()`` orders period columns alphabetically ("post" before
    "pre"), so the frames are explicitly reindexed to pre/post order.
    """
    def _pivot(col: str) -> pd.DataFrame:
        out = (
            weekly.groupby(["user_id", "period"])[col]
            .mean()
            .unstack(fill_value=np.nan)
            .reindex(columns=["pre", "post"])
            .reset_index()
        )
        return out

    pivot = _pivot("revenue_log")
    pivot.columns = ["user_id", "pre_mean_log", "post_mean_log"]

    rev_pivot = _pivot("revenue")
    rev_pivot.columns = ["user_id", "pre_mean_rev", "post_mean_rev"]

    conv_pivot = _pivot("converted")
    conv_pivot.columns = ["user_id", "pre_conv_rate", "post_conv_rate"]

    users = pivot.merge(rev_pivot, on="user_id").merge(conv_pivot, on="user_id")

    cov = weekly.drop_duplicates("user_id")[
        ["user_id"] + OBSERVED_COVARIATES + [HIDDEN_COVARIATE, "exposed", "group"]
    ]
    users = users.merge(cov, on="user_id")

    rng = np.random.default_rng(cfg.seed)
    users["enroll_order"] = rng.permutation(len(users)) + 1  # 1..n arrival order
    users["p_exposed"] = p_exposed
    return users.sort_values("user_id").reset_index(drop=True)
