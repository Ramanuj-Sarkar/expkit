# expkit — a from-scratch experimentation & causal-inference toolkit

`expkit` is a small Python library that simulates a marketing/product experiment
with **known ground truth**, then implements — from scratch — four ways of
measuring the effect of a treatment on the *same* dataset:

1. **Frequentist A/B testing** (Welch t-test, chi-square conversions, CIs, power/sample-size planning)
2. **Sequential testing** (group-sequential alpha-spending boundaries, SPRT, type-I-error studies)
3. **Difference-in-differences** (2×2 estimator, clustered SEs, parallel-trends diagnostics)
4. **Propensity-score matching** (logistic PS, NN matching with caliper + common support, balance diagnostics)

…plus an independent **DoWhy** backdoor-adjustment cross-check, a comparison
framework that scores every method against the ground truth, and a self-contained
**Plotly dashboard** that shows where the methods agree and disagree.

> The point is not "which method is best" — it is *why* they disagree: each
> method answers the same causal question under different assumptions, and the
> simulated dataset is designed so those assumptions matter.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python ≥ 3.10 (the project was built and tested on 3.13; DoWhy ≥ 0.9 needs
Python < 3.14).

## Quick start

```bash
# simulate, run all four methods + DoWhy, compare, and write dashboards for
# both the quasi-experimental and the randomized scenario
python scripts/run_full_analysis.py --scenario both --n-users 8000

# open the report
open results/dashboard_quasi.html
```

Or from Python:

```python
from expkit.analysis import run_full_analysis, print_summary
from expkit.simulate import SimulationConfig
from expkit.viz import build_dashboard

results = run_full_analysis(SimulationConfig(n_users=8000, seed=42))  # quasi scenario
print_summary(results)
build_dashboard(results, "results/dashboard_quasi.html")
```

## The experiment design (the DGP)

`expkit.simulate` generates a 12-week marketing experiment (6 pre + 6 post
weeks) for `n_users` users. Weekly revenue is **log-normal**, so every
estimator targets the *log-scale* ATT `log_ate`; the revenue lift is
`exp(log_ate) - 1` (~19.7% for the default `log_ate = 0.18`).

The world contains:

- **observed confounders** — `engagement`, `tenure_log`, `prior_spend_log` —
  that drive *both* who gets exposed (targeted rollout) and how much users
  spend;
- a **hidden, time-invariant confounder** that no estimator is allowed to see
  (only DiD can absorb it);
- a **common post-period shock** (e.g. a holiday campaign) that hits every user;
- the true causal effect `log_ate`, applied only to exposed users in post weeks.

In the default **quasi-experimental scenario** the rollout is targeted, so a
naive A/B comparison mixes the true effect with selection bias *and* the
uncontrolled time shock. With `randomized=True` the exposure is a fair coin
flip — the clean RCT in which all four methods agree.

## What the methods assume (and where they disagree)

| Method | Question it answers | Key assumptions | In the quasi scenario |
|---|---|---|---|
| Frequentist A/B | ATE of exposure, post period | randomization | **fails**: selection + shock bias the estimate high (≈ 3× the truth) |
| Sequential testing | Same as A/B, but with valid error control under peeking | randomization + continuous-monitoring framework | same bias, but stops early *with calibrated type-I error*; under the null, naive peeking rejects ~3× more often than the nominal 5% |
| Difference-in-differences | ATT under parallel trends | no time-varying confounding, parallel pre-trends | **recovers the truth** (differences away time-invariant bias, including the hidden confounder) |
| Propensity-score matching | ATT, controlling for *observed* confounders | no unobserved confounding, overlap | **mostly corrects** the selection bias, but retains the hidden-confounder bias |
| DoWhy backdoor | same adjustment as PSM, independent implementation | same as PSM | agrees with PSM (independent cross-check) |

The comparison module quantifies this: it reports each estimate's bias vs. the
known truth, whether the CI covers the truth, pairwise CI overlap, and a
plain-language narrative.

## Library layout

```
src/expkit/
├── simulate.py          # SimulationConfig, DGP, ExperimentDataset (ground truth)
├── frequentist_ab.py    # Welch t-test, chi-square, CIs, sample-size planning
├── sequential.py        # OBF/Pocock boundaries (Armitage recursion), SPRT, error studies
├── did.py               # 2x2 DiD + clustered regression SEs, parallel-trends tests
├── psm.py               # logistic PS, NN matching, caliper, balance diagnostics
├── dowhy_crosscheck.py  # DoWhy backdoor.linear_regression / .propensity_score_matching
├── compare.py           # MethodResult, ComparisonFrame, agreement narratives
├── analysis.py          # run_full_analysis(): the end-to-end pipeline
├── viz.py               # Plotly figures + self-contained HTML dashboard (+ Dash app)
└── cli.py               # expkit-run command line
```

## The dashboard

`build_dashboard` renders a single self-contained HTML file (Plotly.js
embedded, no server needed) with six tabs:

- **Overview** — scenario, ground truth, weekly revenue trends, distributions
- **A/B testing** — estimate + CI, conversion chi-square
- **Sequential testing** — boundaries vs. observed path, type-I error under
  peeking, power, SPRT path
- **DiD** — pre/post trends, placebo DiDs, parallel-trends test
- **PSM** — propensity overlap, love plot (balance before/after)
- **Comparison** — forest plot vs. truth, comparison table, agreement narrative

A live Dash app is also available:

```python
from expkit.analysis import run_full_analysis
from expkit.viz import dash_app

dash_app(run_full_analysis()).run(debug=True)
```

## Tests

```bash
pytest            # or: .venv/bin/python -m pytest
```

The suite cross-checks the from-scratch implementations against scipy
(`ttest_ind`, `chi2_contingency`), validates boundary calibration via Monte
Carlo type-I-error studies, and asserts the headline scientific claims (DiD
recovers the truth under parallel trends; PSM beats naive A/B on the quasi
scenario; balance improves after matching; the RCT makes everyone agree).

## Reproducing the results

A folder called `results/` is generated by the analysis.
It contains the artifacts from the shipped run:
`comparison_{quasi,rct}.csv`, `balance_{quasi,rct}.csv`,
`results_{quasi,rct}.json`, and `dashboard_{quasi,rct}.html`.

## Extensions (ideas)

- matched DiD / double-robust estimators, augmented inverse-propensity weighting;
- covariate-adaptive randomization and CUPED-style pre-period covariates for A/B;
- sequential *confidence intervals* with stagewise ordering (the boundaries here
  are for testing; the final CI is normal-based);
- binary-outcome DiD (logit/linear-probability), cluster-randomized designs;
- RDD-style designs and instrumental variables as further comparison rows.
