"""Drift detection on the live score distribution.

A policy's guarantee is conditional on the scores it was fitted against. When the line
changes -- new lighting, a different supplier, a smudged lens -- the thresholds keep being
applied and the certified bound quietly stops describing reality. Nothing errors; the
numbers just become wrong. Detecting that is the difference between a demo and a system
somebody can leave running.

Two complementary tests:

* **PSI** (Population Stability Index) -- bin-wise, interpretable, and the convention in
  regulated settings. Rules of thumb: <0.1 stable, 0.1-0.25 moderate, >0.25 significant.
* **Two-sample KS** -- distribution-free and sensitive to shape changes PSI's coarse
  binning can miss, at the cost of a p-value that gets tiny for large n regardless of
  practical significance.

Neither alone is enough: PSI has no significance calibration, KS has no effect size. We
alert on PSI (effect size) confirmed by KS (significance).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import ks_2samp

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def prevalence_matched_reference(
    scores: np.ndarray,
    labels: np.ndarray,
    prevalence: float,
    *,
    size: int = 20_000,
    seed: int = 0,
) -> np.ndarray:
    """Resample the calibration scores to the line's defect rate.

    Without this the comparison is meaningless. The calibration split is ~50% defective by
    benchmark construction; a line runs at 1-5%. Comparing the two directly measures the
    *class balance* difference and reports it as drift, so the alarm fires on every healthy
    run -- and an alarm that always fires is one operators learn to ignore.

    Matching the mixture first means a trip indicates the scores themselves moved, which is
    the thing that actually invalidates the certified bounds.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    defects = scores[labels == 1]
    normals = scores[labels == 0]
    if defects.size == 0 or normals.size == 0:
        return scores

    rng = np.random.default_rng(seed)
    n_defect = int(round(size * float(prevalence)))
    return np.concatenate([
        rng.choice(defects, n_defect, replace=True),
        rng.choice(normals, size - n_defect, replace=True),
    ])


@dataclass(frozen=True, slots=True)
class DriftResult:
    psi: float
    ks_statistic: float
    ks_pvalue: float
    n_reference: int
    n_live: int
    n_distinct: int
    """Distinct live scores -- the effective sample size for a distribution comparison."""
    alert: bool
    severity: str
    message: str

    def as_dict(self) -> dict:
        return asdict(self)


def population_stability_index(
    reference: np.ndarray, live: np.ndarray, *, bins: int = 10, epsilon: float = 1e-6
) -> float:
    """PSI of ``live`` against ``reference``.

    Bin edges come from the reference *quantiles*, not equal widths, so each bin carries
    comparable mass and the statistic is not dominated by whichever bin happens to be
    crowded. ``epsilon`` floors empty bins, which would otherwise make PSI infinite the
    first time a bin goes unvisited.
    """
    reference = np.asarray(reference, dtype=float)
    live = np.asarray(live, dtype=float)
    if reference.size == 0 or live.size == 0:
        return float("nan")

    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if edges.size < 3:
        return 0.0

    ref_frac = np.maximum(np.histogram(reference, bins=edges)[0] / reference.size, epsilon)
    live_frac = np.maximum(np.histogram(live, bins=edges)[0] / live.size, epsilon)
    return float(np.sum((live_frac - ref_frac) * np.log(live_frac / ref_frac)))


def detect_drift(
    reference: np.ndarray,
    live: np.ndarray,
    *,
    bins: int = 10,
    psi_threshold: float = PSI_SIGNIFICANT,
    ks_alpha: float = 0.01,
    min_live: int = 50,
    min_distinct: int = 50,
) -> DriftResult:
    """Compare a live score window against the calibration distribution.

    ``min_live`` guards against alerting on the first handful of units, where both tests
    are noise.

    ``min_distinct`` guards against a subtler failure. In a replay the stream is drawn
    *with replacement* from a small held-out pool, so its effective sample size is the
    number of distinct scores, not the number of rows -- streaming 5,000 units drawn from
    30 distinct values carries exactly 30 values' worth of information, and both tests
    read the resulting lumpiness as drift. On a real line every unit is a fresh sample and
    this bound is never reached; in replay it is what stops the screen crying wolf.
    """
    reference = np.asarray(reference, dtype=float)
    live = np.asarray(live, dtype=float)

    psi = population_stability_index(reference, live, bins=bins)
    if reference.size and live.size:
        ks = ks_2samp(reference, live)
        ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
    else:
        ks_stat, ks_p = float("nan"), float("nan")

    n_distinct = int(np.unique(live).size) if live.size else 0
    thin = live.size < min_live
    repetitive = n_distinct < min_distinct
    underpowered = thin or repetitive
    significant = psi >= psi_threshold and ks_p < ks_alpha
    alert = significant and not underpowered

    if thin:
        severity, message = "insufficient", (
            f"Only {live.size} live units; need {min_live} before drift is assessable."
        )
    elif repetitive:
        severity, message = "insufficient", (
            f"{live.size} live units but only {n_distinct} distinct scores. The effective "
            f"sample size is {n_distinct}, below the {min_distinct} needed to distinguish "
            "drift from resampling noise. Expected during replay, which draws with "
            "replacement from a small held-out pool; on a live line each unit is a fresh "
            "sample and this clears on its own."
        )
    elif alert:
        severity, message = "significant", (
            f"PSI {psi:.3f} with KS p={ks_p:.2g}: the live score distribution no longer "
            "matches the calibration set. The certified risk bounds do not apply to units "
            "scored under these conditions. Recalibrate before trusting the gate."
        )
    elif psi >= PSI_MODERATE:
        severity, message = "moderate", (
            f"PSI {psi:.3f}: some movement, not yet conclusive. Worth watching."
        )
    else:
        severity, message = "stable", f"PSI {psi:.3f}: consistent with the calibration set."

    return DriftResult(
        psi=psi,
        ks_statistic=ks_stat,
        ks_pvalue=ks_p,
        n_reference=int(reference.size),
        n_live=int(live.size),
        n_distinct=n_distinct,
        alert=alert,
        severity=severity,
        message=message,
    )


def agreement_stats(
    model_decisions: np.ndarray, human_verdicts: np.ndarray, scores: np.ndarray
) -> dict:
    """How often the human agrees with where the model leaned inside the deferral band.

    Every unit here was deferred, so the model expressed no opinion strong enough to act
    on. Comparing the human verdict against which half of the band the unit fell in tells
    you whether the band is ordered usefully -- if verdicts look random with respect to
    score, the deferral region carries no signal and the thresholds are badly placed.
    """
    human = np.asarray(human_verdicts).astype(int)
    scores = np.asarray(scores, dtype=float)
    n = human.size
    if n == 0:
        return {"n": 0}

    median = float(np.median(scores))
    upper_half = scores >= median
    return {
        "n": n,
        "defect_rate": float(human.mean()),
        "defect_rate_upper_half": float(human[upper_half].mean()) if upper_half.any() else None,
        "defect_rate_lower_half": float(human[~upper_half].mean()) if (~upper_half).any() else None,
        "median_score": median,
        "rank_correlation": _point_biserial(scores, human),
    }


def _point_biserial(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Correlation between score and human verdict. Near zero means the ordering inside
    the band is uninformative."""
    if labels.min() == labels.max():
        return None
    from scipy.stats import pointbiserialr

    return float(pointbiserialr(labels, scores).statistic)
