"""Risk-constrained threshold selection.

This is the part that turns an anomaly score -- a real number with no intrinsic meaning --
into a production gate that can state what it lets through.

Two risks, both defined *class-conditionally*:

    R_escape(t_lo) = P(s <  t_lo | y = defect)   defects the automation ships
    R_scrap (t_hi) = P(s >  t_hi | y = normal)   good units the automation destroys

Class-conditional on purpose. VisA's test set is ~50% defective; a real line is 1-5%.
Any prevalence-dependent quantity calibrated on VisA would not transfer. These two do.
Operational figures (escapes per 10k shipped, reviewer headcount) are derived from an
assumed prevalence at *reporting* time -- never used for fitting.

Two properties make the search both correct and trivial:

* **Monotonicity** -- each empirical risk is non-decreasing in its threshold.
* **Separability** -- R_escape depends only on t_lo, R_scrap only on t_hi. There is no
  joint optimisation; each threshold is found independently.

Given monotonicity we use *fixed-sequence testing*: walk candidates from most conservative
outward and stop at the last feasible one. Because the sequence is pre-ordered and the
hypotheses are nested, this controls family-wise error with no Bonferroni penalty over the
grid -- a correction here would be strictly conservative for no gain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta as beta_dist

# --------------------------------------------------------------------------- #
# Clopper-Pearson
# --------------------------------------------------------------------------- #


def clopper_pearson_upper(k: int, n: int, delta: float = 0.05) -> float:
    """Exact (Clopper-Pearson) upper 1-delta confidence bound on a binomial rate.

    ``k`` failures observed out of ``n`` trials. Exact rather than normal-approximate
    because we operate in the regime the normal approximation handles worst: n of order
    50 and k at or near zero.

    With k == n the bound is 1.0; with k == 0 it is 1 - delta**(1/n), which is the
    *achievable floor* for a calibration set of size n -- no threshold rule can certify a
    risk below it, however good the model is.
    """
    if n <= 0:
        return 1.0
    if not 0 <= k <= n:
        raise ValueError(f"k={k} out of range for n={n}")
    if k == n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def achievable_floor(n: int, delta: float = 0.05) -> float:
    """Tightest risk certifiable from ``n`` calibration samples, i.e. the k=0 bound.

    Surfaced in the UI as a hard wall. With VisA's ~70 calibration anomalies per object
    this is ~4.2%, so a claim of "escape <= 0.5%" is not available at any threshold --
    a property of the sample size, not of the model or the estimator.
    """
    if n <= 0:
        return 1.0
    return float(1.0 - delta ** (1.0 / n))


# --------------------------------------------------------------------------- #
# Threshold search
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ThresholdFit:
    """One side of the policy, with the evidence that produced it."""

    threshold: float
    n: int
    """Calibration samples of the relevant class."""
    k: int
    """Violations at this threshold (escapes, or false scraps)."""
    empirical_risk: float
    risk_upper_bound: float
    ceiling: float
    delta: float
    floor: float
    feasible: bool
    """False when even the most conservative threshold cannot meet the ceiling."""

    def audit_line(self, name: str) -> str:
        return (
            f"{name}: t={self.threshold:.6g}  {self.k}/{self.n} violations  "
            f"empirical={self.empirical_risk:.4f}  "
            f"UCB({1 - self.delta:.0%})={self.risk_upper_bound:.4f}  "
            f"ceiling={self.ceiling:.4f}  floor={self.floor:.4f}  "
            f"{'OK' if self.feasible else 'INFEASIBLE'}"
        )


def fit_pass_threshold(
    defect_scores: np.ndarray, alpha: float, delta: float = 0.05
) -> ThresholdFit:
    """Largest ``t_lo`` whose escape-rate upper bound still satisfies ``alpha``.

    Larger t_lo means more units auto-passed, so we want the largest feasible one.
    Candidates are the defect scores themselves: escape count only changes as t_lo crosses
    one. Using ``t_lo = s_(k)`` (a defect score) with a strict ``s < t_lo`` rule escapes
    exactly the k defects strictly below it.
    """
    s = np.sort(np.asarray(defect_scores, dtype=float))
    n = s.size
    floor = achievable_floor(n, delta)

    if n == 0:
        return ThresholdFit(-math.inf, 0, 0, 0.0, 1.0, alpha, delta, 1.0, False)

    # Candidates in increasing order. Distinct values only: with ties, the escape count
    # jumps by the multiplicity, so counts are computed rather than assumed.
    candidates = np.concatenate([np.unique(s), [math.nextafter(s[-1], math.inf)]])

    best: ThresholdFit | None = None
    for t in candidates:
        k = int(np.searchsorted(s, t, side="left"))  # exactly #{s_i < t}
        ucb = clopper_pearson_upper(k, n, delta)
        if ucb > alpha:
            break  # monotone: nothing further out can satisfy the ceiling
        best = ThresholdFit(float(t), n, k, k / n, ucb, alpha, delta, floor, True)

    if best is None:
        # Even auto-passing nothing fails the ceiling -- alpha is below the floor.
        return ThresholdFit(
            float(s[0]), n, 0, 0.0, clopper_pearson_upper(0, n, delta), alpha, delta, floor, False
        )
    return best


def fit_reject_threshold(
    normal_scores: np.ndarray, beta: float, delta: float = 0.05
) -> ThresholdFit:
    """Smallest ``t_hi`` whose false-scrap upper bound still satisfies ``beta``.

    Mirror image of :func:`fit_pass_threshold`: smaller t_hi auto-rejects more, so we want
    the smallest feasible one. Rule is ``s > t_hi``, so ``t_hi = s_(n-1-k)`` scraps exactly
    the k normals strictly above it.
    """
    s = np.sort(np.asarray(normal_scores, dtype=float))
    n = s.size
    floor = achievable_floor(n, delta)

    if n == 0:
        return ThresholdFit(math.inf, 0, 0, 0.0, 1.0, beta, delta, 1.0, False)

    # Candidates in decreasing order (most conservative first), distinct values only.
    candidates = np.concatenate([np.unique(s)[::-1], [math.nextafter(s[0], -math.inf)]])

    best: ThresholdFit | None = None
    for t in candidates:
        k = n - int(np.searchsorted(s, t, side="right"))  # exactly #{s_i > t}
        ucb = clopper_pearson_upper(k, n, delta)
        if ucb > beta:
            break
        best = ThresholdFit(float(t), n, k, k / n, ucb, beta, delta, floor, True)

    if best is None:
        return ThresholdFit(
            float(s[-1]), n, 0, 0.0, clopper_pearson_upper(0, n, delta), beta, delta, floor, False
        )
    return best


# --------------------------------------------------------------------------- #
# Full policy fit
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class PolicyFit:
    """A committed decision policy plus the complete audit record behind it."""

    t_lo: float
    t_hi: float
    pass_fit: ThresholdFit
    reject_fit: ThresholdFit
    degenerate: bool = False
    """True when the risk ceilings left no deferral band; see the note in ``fit_policy``."""
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def feasible(self) -> bool:
        return self.pass_fit.feasible and self.reject_fit.feasible

    def audit(self) -> str:
        lines = [
            self.pass_fit.audit_line("t_lo (auto-pass) "),
            self.reject_fit.audit_line("t_hi (auto-reject)"),
        ]
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


def fit_policy(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    alpha: float,
    beta: float,
    delta: float = 0.05,
) -> PolicyFit:
    """Fit both thresholds on a labelled calibration set.

    ``labels`` uses 1 == defect. Separability means the two fits are independent; the only
    coupling is the ordering constraint handled below.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")

    pass_fit = fit_pass_threshold(scores[labels == 1], alpha, delta)
    reject_fit = fit_reject_threshold(scores[labels == 0], beta, delta)

    warnings: list[str] = []
    if not pass_fit.feasible:
        warnings.append(
            f"alpha={alpha:.3g} is below the achievable floor {pass_fit.floor:.3g} for "
            f"n={pass_fit.n} calibration defects. No auto-pass threshold can be certified; "
            "collect more labelled defects or relax alpha."
        )
    if not reject_fit.feasible:
        warnings.append(
            f"beta={beta:.3g} is below the achievable floor {reject_fit.floor:.3g} for "
            f"n={reject_fit.n} calibration normals. No auto-reject threshold can be "
            "certified; collect more labelled normals or relax beta."
        )

    t_lo, t_hi = pass_fit.threshold, reject_fit.threshold
    degenerate = False
    if t_lo > t_hi:
        # The ceilings admit no deferral band: every unit would be auto-decided, and the
        # overlap region would be *both* auto-passed and auto-rejected. Collapse to a
        # single cut so the rule stays well defined, and say so loudly -- at ~70
        # calibration defects this is far more often a small-sample artifact than a model
        # genuinely good enough to run unattended.
        mid = 0.5 * (t_lo + t_hi)
        t_lo = t_hi = mid
        degenerate = True
        warnings.append(
            "Deferral band is empty (t_lo > t_hi): the risk ceilings are loose enough that "
            "every unit is auto-decided. Collapsed to a single cut. Verify on held-out data "
            "before trusting this -- with a small calibration set it is usually an artifact."
        )

    return PolicyFit(
        t_lo=t_lo,
        t_hi=t_hi,
        pass_fit=pass_fit,
        reject_fit=reject_fit,
        degenerate=degenerate,
        warnings=tuple(warnings),
    )
