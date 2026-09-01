"""Command-line entry point: ``expkit-run``.

Runs the full pipeline (simulate -> four methods + DoWhy -> comparison ->
Plotly dashboard) for one or both scenarios and prints a text summary.
"""

from __future__ import annotations

import argparse
import os
import sys

from expkit.analysis import print_summary, run_full_analysis
from expkit.simulate import SimulationConfig
from expkit.viz import build_dashboard


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="expkit-run",
        description="Run the expkit experimentation & causal-inference analysis pipeline.",
    )
    parser.add_argument(
        "--scenario", choices=["quasi", "rct", "both"], default="both",
        help="quasi = targeted-rollout (methods disagree); rct = clean randomization (methods agree)",
    )
    parser.add_argument("--n-users", type=int, default=8000, help="number of simulated users")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--out-dir", default="results", help="output directory")
    parser.add_argument("--n-sims", type=int, default=800, help="simulations for the type-I error study")
    parser.add_argument("--no-dowhy", action="store_true", help="skip the DoWhy cross-check")
    args = parser.parse_args(argv)

    scenarios = ["quasi", "rct"] if args.scenario == "both" else [args.scenario]
    os.makedirs(args.out_dir, exist_ok=True)

    for scenario in scenarios:
        cfg = SimulationConfig(n_users=args.n_users, seed=args.seed, randomized=(scenario == "rct"))
        results = run_full_analysis(
            cfg, out_dir=args.out_dir, n_sims=args.n_sims, run_dowhy=not args.no_dowhy
        )
        print_summary(results)
        html_path = build_dashboard(
            results, os.path.join(args.out_dir, f"dashboard_{scenario}.html")
        )
        print(f"\nDashboard written to: {html_path}")
        print()

    print("All artifacts are under:", os.path.abspath(args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
