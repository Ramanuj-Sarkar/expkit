"""expkit: from-scratch experimentation and causal-inference toolkit.

Modules
-------
simulate         : data-generating processes for marketing/product experiments
frequentist_ab   : Welch t-tests, chi-square conversions, power, CIs
sequential       : group-sequential alpha spending, SPRT, type-I error studies
did              : difference-in-differences (2x2 + regression, parallel-trends tests)
psm              : propensity-score matching (logit, NN matching, balance diagnostics)
dowhy_crosscheck : DoWhy-based backdoor adjustment as an independent cross-check
compare          : cross-method comparison tables and agreement summaries
viz              : Plotly figures and the self-contained HTML dashboard
cli              : command-line entry point (``expkit-run``)
"""
from expkit.simulate import SimulationConfig, ExperimentDataset, simulate_marketing_experiment

__version__ = "0.1.0"

__all__ = [
    "SimulationConfig",
    "ExperimentDataset",
    "simulate_marketing_experiment",
    "__version__",
]
