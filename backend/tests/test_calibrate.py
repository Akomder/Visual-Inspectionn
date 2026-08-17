"""Tests for the risk-constrained threshold search.

Every risk claim the system makes rests on this module, so it is tested against an
independent implementation (scipy's beta quantile / binomial CDF) rather than against
itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import binom

from vi.calibrate import (
    achievable_floor,
    clopper_pearson_upper,
    fit_pass_threshold,
    fit_policy,
    fit_reject_threshold,
)
from vi.policy import Decision, Policy, project

# --------------------------------------------------------------------------- #
# Clopper-Pearson
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("n", [1, 5, 42, 70, 100, 1000])
@pytest.mark.parametrize("frac", [0.0, 0.01, 0.1, 0.5, 0.9, 1.0])
def test_cp_upper_inverts_the_binomial_cdf(n: int, frac: float) -> None:
    """The CP upper bound p* satisfies P(X <= k; n, p*) == delta. Check that directly,
    which is the definition, independent of how we compute it."""
    k = int(round(frac * n))
    delta = 0.05
    p = clopper_pearson_upper(k, n, delta)
    if k == n:
        assert p == 1.0
        return
    assert binom.cdf(k, n, p) == pytest.approx(delta, abs=1e-9)


@pytest.mark.parametrize("n", [1, 10, 70, 500])
def test_cp_upper_is_monotone_in_k(n: int) -> None:
    bounds = [clopper_pearson_upper(k, n, 0.05) for k in range(n + 1)]
    assert bounds == sorted(bounds)


def test_cp_upper_exceeds_the_point_estimate() -> None:
    """An upper bound that fell below the observed rate would be worse than useless."""
    for n in (10, 70, 300):
        for k in range(n + 1):
            assert clopper_pearson_upper(k, n, 0.05) >= k / n - 1e-12


def test_achievable_floor_matches_the_zero_failure_bound() -> None:
    for n in (1, 42, 70, 800):
        assert achievable_floor(n, 0.05) == pytest.approx(clopper_pearson_upper(0, n, 0.05))


def test_achievable_floor_for_visa_sized_calibration_sets() -> None:
    """The headline sample-size fact: ~70 calibration defects cannot certify 0.5%.

    This is not a limitation of our estimator -- it is the tightest bound any method can
    give at this n. The UI surfaces it as a hard wall.
    """
    assert achievable_floor(70, 0.05) == pytest.approx(0.0418, abs=5e-4)
    assert achievable_floor(70, 0.05) > 0.005
    # Pooling all 12 objects (~840 defects) tightens it below 0.5%, which is why pooled
    # calibration is offered as an explicit option.
    assert achievable_floor(840, 0.05) < 0.005


def test_cp_upper_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError):
        clopper_pearson_upper(5, 3)
    assert clopper_pearson_upper(0, 0) == 1.0


# --------------------------------------------------------------------------- #
# Threshold search
# --------------------------------------------------------------------------- #


def test_pass_threshold_recovers_a_known_cut_on_separable_scores() -> None:
    """Perfectly separated classes: every normal must be auto-passed.

    Note the threshold lands *above* the lowest defect score, not at it. The objective is
    to maximise automation subject to the ceiling, and at alpha=5% with n=200 the search
    can afford a few escapes (CP(k,200) <= 0.05 up to k=5) while still certifying the
    bound. Stopping at zero escapes would be leaving automation on the table for no gain
    in guarantee.
    """
    normals = np.linspace(0.0, 1.0, 200)
    defects = np.linspace(2.0, 3.0, 200)
    fit = fit_pass_threshold(defects, alpha=0.05, delta=0.05)

    assert fit.feasible
    assert fit.threshold >= 2.0
    assert (normals < fit.threshold).all(), "a perfectly separable normal was not automated"
    assert fit.risk_upper_bound <= 0.05
    assert fit.k == int((defects < fit.threshold).sum())


def test_pass_threshold_escapes_nothing_when_alpha_forces_it() -> None:
    """At the floor, the search must sit at the lowest defect score and escape nothing."""
    defects = np.linspace(2.0, 3.0, 200)
    floor = achievable_floor(200, 0.05)
    fit = fit_pass_threshold(defects, alpha=floor, delta=0.05)
    assert fit.k == 0
    assert fit.threshold == pytest.approx(2.0)


def test_pass_threshold_violation_count_is_exact() -> None:
    """The reported k must equal the defects the threshold actually escapes -- including
    under ties, where a positional assumption would be wrong."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        defects = rng.integers(0, 5, size=60).astype(float)  # heavy ties on purpose
        fit = fit_pass_threshold(defects, alpha=0.2, delta=0.05)
        assert fit.k == int((defects < fit.threshold).sum())


def test_reject_threshold_violation_count_is_exact() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        normals = rng.integers(0, 5, size=60).astype(float)
        fit = fit_reject_threshold(normals, beta=0.2, delta=0.05)
        assert fit.k == int((normals > fit.threshold).sum())


def test_thresholds_respect_their_ceilings() -> None:
    """The defining property: the certified bound never exceeds the requested ceiling."""
    rng = np.random.default_rng(2)
    for alpha in (0.05, 0.1, 0.25):
        for _ in range(30):
            defects = rng.normal(2.0, 1.0, size=120)
            fit = fit_pass_threshold(defects, alpha=alpha)
            if fit.feasible:
                assert fit.risk_upper_bound <= alpha + 1e-12


def test_pass_threshold_is_maximal() -> None:
    """We want the *largest* feasible t_lo -- automation is the objective. Nudging it past
    the chosen value must break the guarantee."""
    rng = np.random.default_rng(3)
    defects = rng.normal(2.0, 1.0, size=200)
    alpha = 0.10
    fit = fit_pass_threshold(defects, alpha=alpha)
    assert fit.feasible
    bigger = np.unique(defects)
    bigger = bigger[bigger > fit.threshold]
    if bigger.size:
        k = int((defects < bigger[0]).sum())
        assert clopper_pearson_upper(k, defects.size, 0.05) > alpha


def test_reject_threshold_is_minimal() -> None:
    rng = np.random.default_rng(4)
    normals = rng.normal(0.0, 1.0, size=200)
    beta = 0.10
    fit = fit_reject_threshold(normals, beta=beta)
    assert fit.feasible
    smaller = np.unique(normals)
    smaller = smaller[smaller < fit.threshold]
    if smaller.size:
        k = int((normals > smaller[-1]).sum())
        assert clopper_pearson_upper(k, normals.size, 0.05) > beta


def test_infeasible_when_ceiling_is_below_the_floor() -> None:
    """Asking for 0.5% escape from 70 defects must fail loudly, not silently return a
    threshold that cannot support the claim."""
    defects = np.linspace(2.0, 3.0, 70)
    fit = fit_pass_threshold(defects, alpha=0.005, delta=0.05)
    assert not fit.feasible
    assert fit.floor > 0.005


def test_empty_calibration_class_is_infeasible_not_a_crash() -> None:
    fit = fit_pass_threshold(np.array([]), alpha=0.05)
    assert not fit.feasible
    assert fit.threshold == -math.inf


# --------------------------------------------------------------------------- #
# Full policy
# --------------------------------------------------------------------------- #


def _labelled(normals: np.ndarray, defects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.concatenate([normals, defects])
    labels = np.concatenate([np.zeros(normals.size, int), np.ones(defects.size, int)])
    return scores, labels


def test_policy_orders_thresholds_and_partitions_the_score_line() -> None:
    rng = np.random.default_rng(5)
    normals = rng.normal(0.0, 1.0, size=300)
    defects = rng.normal(3.0, 1.0, size=300)
    scores, labels = _labelled(normals, defects)
    fit = fit_policy(scores, labels, alpha=0.1, beta=0.05)

    assert fit.feasible
    assert fit.t_lo <= fit.t_hi
    policy = Policy.from_fit(fit)
    for s in (-10.0, fit.t_lo, 0.5 * (fit.t_lo + fit.t_hi), fit.t_hi, 10.0):
        assert policy.decide(s) in set(Decision)


def test_policy_boundaries_are_half_open_as_documented() -> None:
    policy = Policy(t_lo=1.0, t_hi=2.0, alpha_escape=0.1, beta_scrap=0.05, delta=0.05)
    assert policy.decide(0.999) is Decision.AUTO_PASS
    assert policy.decide(1.0) is Decision.DEFER  # rule is s < t_lo, strictly
    assert policy.decide(2.0) is Decision.DEFER  # rule is s > t_hi, strictly
    assert policy.decide(2.001) is Decision.AUTO_REJECT


def test_degenerate_band_is_collapsed_and_flagged() -> None:
    """Wildly separated classes with loose ceilings leave no deferral band. That must be
    reported, not silently produce a rule where a unit is both passed and rejected."""
    normals = np.linspace(0.0, 0.1, 300)
    defects = np.linspace(100.0, 101.0, 300)
    scores, labels = _labelled(normals, defects)
    fit = fit_policy(scores, labels, alpha=0.3, beta=0.3)
    assert fit.degenerate
    assert fit.t_lo == fit.t_hi
    assert any("Deferral band is empty" in w for w in fit.warnings)


def test_policy_warns_when_alpha_is_unreachable() -> None:
    normals = np.linspace(0.0, 1.0, 70)
    defects = np.linspace(2.0, 3.0, 70)
    scores, labels = _labelled(normals, defects)
    fit = fit_policy(scores, labels, alpha=0.005, beta=0.05)
    assert not fit.feasible
    assert any("achievable floor" in w for w in fit.warnings)


def test_fit_policy_validates_shapes() -> None:
    with pytest.raises(ValueError):
        fit_policy(np.zeros(5), np.zeros(4), alpha=0.05, beta=0.05)


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #


def test_projection_rates_are_prevalence_free_but_counts_are_not() -> None:
    """Class-conditional rates must not move with the assumed prevalence; the per-unit
    figures derived from them must."""
    rng = np.random.default_rng(6)
    normals = rng.normal(0.0, 1.0, size=400)
    defects = rng.normal(3.0, 1.0, size=400)
    scores, labels = _labelled(normals, defects)
    fit = fit_policy(scores, labels, alpha=0.1, beta=0.05)
    policy = Policy.from_fit(fit)

    p_low = project(policy, scores, labels, prevalence=0.01)
    p_high = project(policy, scores, labels, prevalence=0.20)

    assert p_low.escape_rate == pytest.approx(p_high.escape_rate)
    assert p_low.scrap_rate == pytest.approx(p_high.scrap_rate)
    assert p_low.escapes_per_10k < p_high.escapes_per_10k


def test_projection_on_calibration_data_honours_the_fitted_ceiling() -> None:
    rng = np.random.default_rng(7)
    normals = rng.normal(0.0, 1.0, size=500)
    defects = rng.normal(3.0, 1.0, size=500)
    scores, labels = _labelled(normals, defects)
    fit = fit_policy(scores, labels, alpha=0.1, beta=0.05)
    proj = project(Policy.from_fit(fit), scores, labels, prevalence=0.03)
    assert proj.escape_upper_bound <= 0.1 + 1e-12
    assert proj.scrap_upper_bound <= 0.05 + 1e-12


def test_guarantee_holds_out_of_sample() -> None:
    """The check that validates the whole design: fit on calibration, verify on data the
    thresholds never saw. Averaged over many draws the realised escape rate must sit at or
    below the ceiling -- if this fails, nothing built on top of it is trustworthy.
    """
    rng = np.random.default_rng(8)
    alpha = 0.10
    realised = []
    for _ in range(200):
        cal_n, cal_d = rng.normal(0, 1, 300), rng.normal(2.5, 1, 300)
        cal_s, cal_y = _labelled(cal_n, cal_d)
        fit = fit_policy(cal_s, cal_y, alpha=alpha, beta=0.05)

        test_d = rng.normal(2.5, 1, 2000)
        realised.append(float((test_d < fit.t_lo).mean()))

    assert np.mean(realised) <= alpha
    # The bound is per-draw with confidence 1-delta, so allow the nominal 5% of draws to
    # exceed it; a large excess would mean the search is not actually controlling risk.
    assert np.mean(np.array(realised) > alpha) <= 0.10


def test_reviewers_needed_scales_with_deferral() -> None:
    rng = np.random.default_rng(9)
    normals = rng.normal(0.0, 1.0, size=300)
    defects = rng.normal(2.0, 1.0, size=300)
    scores, labels = _labelled(normals, defects)
    fit = fit_policy(scores, labels, alpha=0.1, beta=0.05)
    proj = project(Policy.from_fit(fit), scores, labels, prevalence=0.03)
    assert proj.reviewers_needed(600) == pytest.approx(
        600 * proj.defer_rate * 20.0 / 3600.0
    )
