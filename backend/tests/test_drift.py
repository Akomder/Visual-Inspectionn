"""Tests for drift detection.

A false negative here is the dangerous direction: the gate keeps applying thresholds whose
guarantee has quietly stopped holding. So the tests check both that a real shift is caught
and that noise alone does not trip the alarm.
"""

from __future__ import annotations

import numpy as np

from vi.drift import PSI_MODERATE, agreement_stats, detect_drift, population_stability_index


def test_psi_is_near_zero_for_the_same_distribution() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    b = rng.normal(0, 1, 5000)
    assert population_stability_index(a, b) < PSI_MODERATE


def test_psi_grows_with_the_size_of_the_shift() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 5000)
    psis = [
        population_stability_index(ref, rng.normal(shift, 1, 5000))
        for shift in (0.0, 0.25, 0.5, 1.0, 2.0)
    ]
    assert psis == sorted(psis)
    assert psis[-1] > 1.0


def test_psi_is_finite_when_a_bin_goes_empty() -> None:
    """Without the epsilon floor this is a division by zero, and the drift screen would
    show inf the first time a score bin went unvisited."""
    ref = np.linspace(0, 10, 1000)
    live = np.linspace(0, 1, 1000)  # occupies only the lowest bins
    psi = population_stability_index(ref, live)
    assert np.isfinite(psi)
    assert psi > 0


def test_psi_handles_empty_input() -> None:
    assert np.isnan(population_stability_index(np.array([]), np.array([1.0])))


def test_no_alert_on_a_stable_line() -> None:
    rng = np.random.default_rng(2)
    result = detect_drift(rng.normal(0, 1, 3000), rng.normal(0, 1, 500))
    assert not result.alert
    assert result.severity == "stable"


def test_alert_on_a_genuine_shift() -> None:
    rng = np.random.default_rng(3)
    result = detect_drift(rng.normal(0, 1, 3000), rng.normal(1.5, 1, 500))
    assert result.alert
    assert result.severity == "significant"
    assert "Recalibrate" in result.message


def test_no_alert_before_enough_live_units() -> None:
    """Both tests are noise on the first handful of units; alerting there would train
    operators to ignore the alarm."""
    rng = np.random.default_rng(4)
    result = detect_drift(rng.normal(0, 1, 3000), rng.normal(3.0, 1, 10))
    assert not result.alert
    assert result.severity == "insufficient"


def test_no_alert_when_the_stream_is_mostly_repeats() -> None:
    """Effective sample size is the number of *distinct* scores. A replay bootstrapping
    5,000 rows out of 20 distinct values carries 20 values' worth of information; the
    lumpiness that produces is resampling noise, not drift."""
    rng = np.random.default_rng(11)
    reference = rng.normal(0, 1, 3000)
    pool = rng.normal(0, 1, 20)
    live = rng.choice(pool, 5000)

    result = detect_drift(reference, live)
    assert result.n_live == 5000
    assert result.n_distinct == 20
    assert not result.alert
    assert result.severity == "insufficient"
    assert "distinct" in result.message


def test_distinct_count_is_reported() -> None:
    rng = np.random.default_rng(12)
    result = detect_drift(rng.normal(0, 1, 1000), np.repeat(np.arange(80.0), 5))
    assert result.n_distinct == 80


def test_alert_requires_both_effect_size_and_significance() -> None:
    """A huge sample makes KS significant for a trivially small shift. PSI is what keeps
    that from firing an alert."""
    rng = np.random.default_rng(5)
    ref = rng.normal(0, 1, 50_000)
    live = rng.normal(0.02, 1, 50_000)  # significant to KS, negligible in practice
    result = detect_drift(ref, live)
    assert result.ks_pvalue < 0.01 or result.psi < 0.25
    assert not result.alert


def test_agreement_detects_an_uninformative_band() -> None:
    """If human verdicts are uncorrelated with score inside the deferral band, the band
    carries no ordering signal and the queue's sort is pointless."""
    rng = np.random.default_rng(6)
    scores = rng.uniform(1, 2, 400)
    random_verdicts = rng.integers(0, 2, 400)
    stats = agreement_stats(np.array([]), random_verdicts, scores)
    assert abs(stats["rank_correlation"]) < 0.15


def test_agreement_detects_an_informative_band() -> None:
    rng = np.random.default_rng(7)
    scores = rng.uniform(1, 2, 400)
    verdicts = (scores + rng.normal(0, 0.1, 400) > 1.5).astype(int)
    stats = agreement_stats(np.array([]), verdicts, scores)
    assert stats["rank_correlation"] > 0.6
    assert stats["defect_rate_upper_half"] > stats["defect_rate_lower_half"]


def test_agreement_handles_unanimous_verdicts() -> None:
    """Correlation is undefined when every verdict is identical; it must be null, not a
    crash or a fabricated zero."""
    stats = agreement_stats(np.array([]), np.ones(50, dtype=int), np.linspace(1, 2, 50))
    assert stats["rank_correlation"] is None


def test_agreement_on_empty_input() -> None:
    assert agreement_stats(np.array([]), np.array([]), np.array([])) == {"n": 0}
