"""Applying a fitted policy, and projecting its operational consequences.

Kept separate from :mod:`vi.calibrate` (which *fits* thresholds) because this module is
what the serving path and the UI both call, and it must stay cheap and side-effect free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from vi.calibrate import PolicyFit, clopper_pearson_upper


class Decision(StrEnum):
    AUTO_PASS = "auto_pass"
    AUTO_REJECT = "auto_reject"
    DEFER = "defer"

    @property
    def is_automated(self) -> bool:
        return self is not Decision.DEFER


@dataclass(frozen=True, slots=True)
class Policy:
    """The decision rule. Immutable once committed -- policies are audit records."""

    t_lo: float
    t_hi: float
    alpha_escape: float
    beta_scrap: float
    delta: float
    object_name: str | None = None

    def decide(self, score: float) -> Decision:
        if score < self.t_lo:
            return Decision.AUTO_PASS
        if score > self.t_hi:
            return Decision.AUTO_REJECT
        return Decision.DEFER

    def decide_many(self, scores: np.ndarray) -> np.ndarray:
        """Vectorised form. Returns an object array of ``Decision`` members.

        Built with ``empty`` + ``fill`` rather than ``np.full``: given a ``StrEnum``,
        ``np.full`` routes through ``asarray`` and silently downgrades the members to plain
        strings, so callers relying on ``Decision`` attributes (``.is_automated``) would
        break while equality comparisons kept working -- exactly the kind of bug that
        survives a test suite checking only ``==``.
        """
        scores = np.asarray(scores, dtype=float)
        out = np.empty(scores.shape, dtype=object)
        out.fill(Decision.DEFER)
        out[scores < self.t_lo] = Decision.AUTO_PASS
        out[scores > self.t_hi] = Decision.AUTO_REJECT
        return out

    @classmethod
    def from_fit(cls, fit: PolicyFit, object_name: str | None = None) -> Policy:
        return cls(
            t_lo=fit.t_lo,
            t_hi=fit.t_hi,
            alpha_escape=fit.pass_fit.ceiling,
            beta_scrap=fit.reject_fit.ceiling,
            delta=fit.pass_fit.delta,
            object_name=object_name,
        )


# --------------------------------------------------------------------------- #
# Operational projection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Projection:
    """What a policy means for a line running at a given prevalence.

    The class-conditional rates are prevalence-free and come straight from the data. The
    per-unit figures below them are *derived* using an assumed prevalence, which is a
    modelling input from the operator -- not something calibration can supply. Both are
    reported so the distinction stays visible.
    """

    prevalence: float

    # class-conditional (prevalence-free)
    escape_rate: float
    """P(auto-pass | defect)."""
    scrap_rate: float
    """P(auto-reject | normal)."""
    defect_defer_rate: float
    normal_defer_rate: float

    # per-unit (prevalence-dependent)
    automation_rate: float
    defer_rate: float
    escapes_per_10k: float
    scrapped_good_per_10k: float

    n_defect: int
    n_normal: int
    escape_upper_bound: float
    scrap_upper_bound: float
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def reviewers_needed(self, units_per_hour: float, seconds_per_review: float = 20.0) -> float:
        """Full-time inspectors implied by the deferral rate. The number that decides
        whether a policy is affordable, and the one operators actually ask for."""
        reviews_per_hour = units_per_hour * self.defer_rate
        return reviews_per_hour * seconds_per_review / 3600.0


def project(
    policy: Policy,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    prevalence: float,
    delta: float | None = None,
) -> Projection:
    """Evaluate ``policy`` on a labelled set and project it onto a line at ``prevalence``.

    Call this with the calibration set to see what was fitted, and with the held-out test
    set to check the guarantee actually holds out of sample. The second is the check that
    validates the whole design.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    delta = policy.delta if delta is None else delta

    decisions = policy.decide_many(scores)
    is_defect = labels == 1
    n_defect = int(is_defect.sum())
    n_normal = int((~is_defect).sum())

    def _rate(mask: np.ndarray, decision: Decision) -> tuple[int, float]:
        n = int(mask.sum())
        if n == 0:
            return 0, float("nan")
        k = int((decisions[mask] == decision).sum())
        return k, k / n

    k_escape, escape_rate = _rate(is_defect, Decision.AUTO_PASS)
    k_scrap, scrap_rate = _rate(~is_defect, Decision.AUTO_REJECT)
    _, defect_defer = _rate(is_defect, Decision.DEFER)
    _, normal_defer = _rate(~is_defect, Decision.DEFER)

    pi = float(prevalence)
    # Reweight the class-conditional deferral rates to the assumed prevalence rather than
    # counting deferrals in this sample, whose class balance is a benchmark artifact.
    defer_rate = pi * _nan_to_zero(defect_defer) + (1 - pi) * _nan_to_zero(normal_defer)

    warnings: list[str] = []
    if n_defect == 0:
        warnings.append("No defects in this sample: escape rate is unestimable.")
    if n_normal == 0:
        warnings.append("No normals in this sample: false-scrap rate is unestimable.")

    return Projection(
        prevalence=pi,
        escape_rate=escape_rate,
        scrap_rate=scrap_rate,
        defect_defer_rate=defect_defer,
        normal_defer_rate=normal_defer,
        automation_rate=1.0 - defer_rate,
        defer_rate=defer_rate,
        escapes_per_10k=10_000 * pi * _nan_to_zero(escape_rate),
        scrapped_good_per_10k=10_000 * (1 - pi) * _nan_to_zero(scrap_rate),
        n_defect=n_defect,
        n_normal=n_normal,
        escape_upper_bound=clopper_pearson_upper(k_escape, n_defect, delta),
        scrap_upper_bound=clopper_pearson_upper(k_scrap, n_normal, delta),
        warnings=tuple(warnings),
    )


def _nan_to_zero(x: float) -> float:
    return 0.0 if math.isnan(x) else x


# --------------------------------------------------------------------------- #
# Risk-coverage curve
# --------------------------------------------------------------------------- #


def risk_coverage_curve(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    beta_scrap: float,
    delta: float = 0.05,
    prevalence: float = 0.03,
    n_points: int = 120,
) -> dict[str, list[float]]:
    """Sweep ``t_lo`` to trace automation rate against escape rate with its bound.

    ``t_hi`` is held at the fit implied by ``beta_scrap`` so the curve varies one thing at
    a time. This is the plot the Policy Studio screen is built around: it shows what
    automation costs in risk, and the upper-bound series shows how much of the apparent
    headroom is real versus an artifact of a small calibration set.
    """
    from vi.calibrate import fit_reject_threshold

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    defects = scores[labels == 1]
    normals = scores[labels == 0]

    reject_fit = fit_reject_threshold(normals, beta_scrap, delta)
    t_hi = reject_fit.threshold
    n_defect = defects.size

    lo, hi = float(scores.min()), float(t_hi)
    grid = np.linspace(lo, hi, n_points) if hi > lo else np.array([lo])

    out: dict[str, list[float]] = {
        "t_lo": [],
        "automation_rate": [],
        "escape_rate": [],
        "escape_upper_bound": [],
    }
    pi = float(prevalence)
    for t_lo in grid:
        k = int((defects < t_lo).sum())
        defect_auto = k / n_defect if n_defect else 0.0
        defect_auto += (defects > t_hi).sum() / n_defect if n_defect else 0.0
        normal_auto = ((normals < t_lo).sum() + (normals > t_hi).sum()) / normals.size
        out["t_lo"].append(float(t_lo))
        out["automation_rate"].append(pi * defect_auto + (1 - pi) * normal_auto)
        out["escape_rate"].append(k / n_defect if n_defect else float("nan"))
        out["escape_upper_bound"].append(clopper_pearson_upper(k, n_defect, delta))
    return out
