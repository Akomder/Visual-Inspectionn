"""Shared logic between the policy endpoints and the replay driver.

Kept out of the routers so that fitting a policy behaves identically whether it is
triggered by Policy Studio, a script, or the recalibration path -- there must be exactly
one implementation of "how thresholds are chosen".
"""

from __future__ import annotations

import math

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from vi.calibrate import PolicyFit, ThresholdFit, fit_policy
from vi.catalog import ScoreSet, load_scores
from vi.config import get_settings
from vi.data.visa import Split
from vi.policy import Policy, Projection, project, risk_coverage_curve
from vi.store.models import Review, Unit


async def review_labels(
    session: AsyncSession, object_name: str, *, blinded_only: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Scores and human verdicts for reviewed units, as extra calibration data.

    Only blinded reviews by default. An unblinded verdict was made with the score and
    heatmap in view, so it is partly an echo of the model; feeding those back would let the
    model confirm its own thresholds and tighten a bound it has not earned.
    """
    stmt = (
        select(Unit.score, Review.verdict)
        .join(Review, Review.unit_id == Unit.id)
        .where(Unit.object_name == object_name)
    )
    if blinded_only:
        stmt = stmt.where(Review.blinded.is_(True))
    rows = (await session.execute(stmt)).all()
    if not rows:
        return np.array([]), np.array([], dtype=int)
    scores = np.array([r[0] for r in rows], dtype=float)
    labels = np.array([r[1] for r in rows], dtype=int)
    return scores, labels


def calibration_arrays(
    scoreset: ScoreSet,
    extra_scores: np.ndarray | None = None,
    extra_labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The calibration set: the held-out cal split, plus any accumulated review labels."""
    cal = scoreset.subset(Split.CAL)
    scores, labels = cal.scores, cal.labels
    if extra_scores is not None and extra_scores.size:
        scores = np.concatenate([scores, extra_scores])
        labels = np.concatenate([labels, extra_labels])
    return scores, labels


def _evidence(fit: ThresholdFit) -> dict:
    return {
        "threshold": fit.threshold,
        "n": fit.n,
        "k": fit.k,
        "empirical_risk": fit.empirical_risk,
        "risk_upper_bound": fit.risk_upper_bound,
        "ceiling": fit.ceiling,
        "floor": fit.floor,
        "feasible": fit.feasible,
    }


def _projection_dict(proj: Projection) -> dict:
    return {
        "prevalence": proj.prevalence,
        "escape_rate": _clean(proj.escape_rate),
        "scrap_rate": _clean(proj.scrap_rate),
        "automation_rate": proj.automation_rate,
        "defer_rate": proj.defer_rate,
        "escapes_per_10k": proj.escapes_per_10k,
        "scrapped_good_per_10k": proj.scrapped_good_per_10k,
        "escape_upper_bound": proj.escape_upper_bound,
        "scrap_upper_bound": proj.scrap_upper_bound,
        "n_defect": proj.n_defect,
        "n_normal": proj.n_normal,
        "reviewers_at_600_uph": proj.reviewers_needed(600.0),
    }


def _clean(x: float) -> float | None:
    """JSON has no NaN. An unestimable rate is null, not zero -- those mean different
    things and conflating them would understate risk."""
    return None if math.isnan(x) else float(x)


def simulate(
    object_name: str,
    *,
    alpha: float,
    beta: float,
    delta: float,
    prevalence: float,
    extra_scores: np.ndarray | None = None,
    extra_labels: np.ndarray | None = None,
) -> tuple[PolicyFit, Policy, dict]:
    """Fit a policy on calibration data and report it on both cal and held-out test."""
    from vi.eval import score_histogram

    scoreset = load_scores(object_name)
    cal_scores, cal_labels = calibration_arrays(scoreset, extra_scores, extra_labels)

    fit = fit_policy(cal_scores, cal_labels, alpha=alpha, beta=beta, delta=delta)
    policy = Policy.from_fit(fit, object_name)

    cal_proj = project(policy, cal_scores, cal_labels, prevalence=prevalence, delta=delta)

    test = scoreset.subset(Split.TEST)
    holdout = (
        project(policy, test.scores, test.labels, prevalence=prevalence, delta=delta)
        if len(test)
        else None
    )

    curve = risk_coverage_curve(
        cal_scores, cal_labels, beta_scrap=beta, delta=delta, prevalence=prevalence
    )
    payload = {
        "object_name": object_name,
        "t_lo": fit.t_lo,
        "t_hi": fit.t_hi,
        "feasible": fit.feasible,
        "degenerate": fit.degenerate,
        "warnings": list(fit.warnings),
        "pass_evidence": _evidence(fit.pass_fit),
        "reject_evidence": _evidence(fit.reject_fit),
        "calibration": _projection_dict(cal_proj),
        "holdout": _projection_dict(holdout) if holdout else None,
        "risk_coverage": [
            {
                "t_lo": curve["t_lo"][i],
                "automation_rate": curve["automation_rate"][i],
                "escape_rate": curve["escape_rate"][i],
                "escape_upper_bound": curve["escape_upper_bound"][i],
            }
            for i in range(len(curve["t_lo"]))
        ],
        "score_histogram": score_histogram(scoreset.scores, scoreset.labels),
        "n_review_labels": int(extra_scores.size) if extra_scores is not None else 0,
    }
    return fit, policy, payload


def object_counts(object_name: str) -> dict[str, dict[str, int]]:
    from vi.data.visa import split_counts

    return split_counts(object_name, get_settings())
