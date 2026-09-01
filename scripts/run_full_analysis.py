#!/usr/bin/env python
"""End-to-end runner.

Simulate the marketing experiment, run all four methods (frequentist A/B,
sequential testing, difference-in-differences, propensity-score matching) plus
DoWhy cross-checks on the same dataset, compare against ground truth, and
render the Plotly dashboard.

Usage::

    python scripts/run_full_analysis.py [--scenario quasi|rct|both] [--n-users 8000]
"""

from expkit.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
