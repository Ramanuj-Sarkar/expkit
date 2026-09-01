"""Shared pytest fixtures and environment setup.

matplotlib (pulled in by DoWhy) needs a writable config dir; point it at a
project-local cache so imports don't spam warnings or try the home dir.
"""

import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".mplcache"))

import pytest  # noqa: E402

from expkit.simulate import SimulationConfig, simulate_marketing_experiment  # noqa: E402


@pytest.fixture(scope="session")
def quasi_dataset():
    cfg = SimulationConfig(n_users=2500, seed=7)
    return simulate_marketing_experiment(cfg)


@pytest.fixture(scope="session")
def rct_dataset():
    cfg = SimulationConfig(n_users=2500, seed=8, randomized=True)
    return simulate_marketing_experiment(cfg)
