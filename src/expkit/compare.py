"""Cross-method comparison: where do the four approaches agree or disagree?

Each method produces an estimate of the same target — the log-scale ATT of
exposure on weekly revenue — together with a confidence interval. The
comparison answers three questions:

1. **Which estimates are close to the ground truth?** (only possible because
   this is a simulation with a known DGP)
2. **Which confidence intervals cover the truth?**
3. **Do the methods agree with each other?** (pairwise CI overlap, sign and
   significance agreement)

The interesting outcome is *disagreement*: a naive A/B test applied to a
quasi-experimental dataset is biased by selection and the common time shock;
sequential testing inherits the same bias (it is the same comparison) but
adds valid error control; DiD differences the pre-period away and is robust to
time-invariant unobserved confounding; PSM fixes only the *observed*
confounding. Seeing which method is closest to ``truth`` is the point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

__all__ = ["MethodResult", "ComparisonFrame"]


@dataclass
class MethodResult:
    """One method's estimate of the log-scale ATT."""

    method: str
    estimate_log: float
    se: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    p_value: Optional[float] = None
    n: Optional[int] = None
    significant: Optional[bool] = None
    detail: dict = field(default_factory=dict)

    @property
    def lift_pct(self) -> float:
        return (np.exp(self.estimate_log) - 1.0) * 100.0

    @property
    def has_ci(self) -> bool:
        return self.ci_low is not None and self.ci_high is not None

    def ci_covers(self, truth_log: float) -> Optional[bool]:
        if not self.has_ci:
            return None
        return bool(self.ci_low <= truth_log <= self.ci_high)


@dataclass
class ComparisonFrame:
    """Comparison of several methods against a known truth."""

    truth_log: float
    rows: list[MethodResult] = field(default_factory=list)

    # ------------------------------------------------------------------ table
    def to_frame(self) -> pd.DataFrame:
        recs = []
        for r in self.rows:
            recs.append(
                {
                    "method": r.method,
                    "estimate_log": r.estimate_log,
                    "lift_pct": r.lift_pct,
                    "se": r.se,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                    "p_value": r.p_value,
                    "n": r.n,
                    "significant": r.significant,
                    "ci_covers_truth": r.ci_covers(self.truth_log),
                    "bias_log": r.estimate_log - self.truth_log,
                    "bias_pct_pts": (np.exp(r.estimate_log) - np.exp(self.truth_log)) * 100.0,
                }
            )
        df = pd.DataFrame(recs)
        df["|bias_log|"] = df["bias_log"].abs()
        return df

    # ------------------------------------------------------------- summaries
    def agreement_summary(self) -> dict:
        df = self.to_frame()
        covers = {r.method: r.ci_covers(self.truth_log) for r in self.rows}
        significant = {r.method: r.significant for r in self.rows}
        signs = {r.method: np.sign(r.estimate_log) for r in self.rows}

        # pairwise CI overlap matrix
        methods = [r.method for r in self.rows]
        overlap = {}
        for i, a in enumerate(self.rows):
            for b in self.rows[i + 1:]:
                if a.has_ci and b.has_ci:
                    lo = max(a.ci_low, b.ci_low)
                    hi = min(a.ci_high, b.ci_high)
                    overlap[f"{a.method} | {b.method}"] = bool(lo <= hi)
                else:
                    overlap[f"{a.method} | {b.method}"] = None

        nonzero = df[df["|bias_log|"].notna()]
        closest = nonzero.sort_values("|bias_log|").iloc[0]["method"] if len(nonzero) else None
        # majority verdict among methods with a significance judgement
        judged = {k: v for k, v in significant.items() if v is not None}
        verdict = "significant" if judged and sum(judged.values()) > len(judged) / 2 else "not significant"

        return {
            "truth_log": self.truth_log,
            "truth_lift_pct": (np.exp(self.truth_log) - 1.0) * 100.0,
            "ci_covers_truth": covers,
            "significant": significant,
            "sign": signs,
            "pairwise_ci_overlap": overlap,
            "closest_to_truth": closest,
            "majority_verdict": verdict,
            "all_signs_agree": len(set(signs.values())) == 1,
        }

    def narrative(self) -> str:
        """Human-readable account of where the methods agree and disagree."""
        s = self.agreement_summary()
        lines = [
            f"Ground truth log-ATE: {s['truth_log']:+.3f} "
            f"(revenue lift {s['truth_lift_pct']:.1f}%).",
            "",
            "Closest to the truth: " + str(s["closest_to_truth"]) + ".",
            "Confidence intervals that cover the truth: "
            + ", ".join(m for m, c in s["ci_covers_truth"].items() if c)
            + (
                "."
                if any(c for c in s["ci_covers_truth"].values())
                else " (none)."
            ),
            "Methods judged significant: "
            + ", ".join(m for m, v in s["significant"].items() if v) + ".",
        ]
        if s["all_signs_agree"]:
            lines.append("All methods agree on the sign of the effect.")
        else:
            lines.append("Methods DISAGREE on the sign of the effect.")
        # pairwise overlaps that fail
        no_overlap = [k for k, v in s["pairwise_ci_overlap"].items() if v is False]
        if no_overlap:
            lines.append("Confidence intervals that do NOT overlap (strong disagreement):")
            for k in no_overlap:
                lines.append(f"  - {k}")
        return "\n".join(lines)
