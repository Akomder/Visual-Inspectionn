"""Tests for prevalence-matched drift references.

Regression coverage for a real defect found by running the app: comparing a live stream at
3-8% defective against the ~50%-defective calibration split flagged the class-balance
difference as drift, so the alarm fired on every healthy run. An alarm that always fires
is one operators learn to ignore, which is strictly worse than no alarm.
"""

from __future__ import annotations

import numpy as np
import pytest

from vi.drift import detect_drift, prevalence_matched_reference


@pytest.fixture
def calibration():
    """A benchmark-style calibration split: 50/50, well separated."""
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(0, 1, 500), rng.normal(5, 1, 500)])
    labels = np.concatenate([np.zeros(500, int), np.ones(500, int)])
    return scores, labels


def _live_stream(prevalence: float, n: int = 2000, shift: float = 0.0, seed: int = 1):
    """A line at the given prevalence, optionally with a genuine score shift."""
    rng = np.random.default_rng(seed)
    is_defect = rng.random(n) < prevalence
    return np.where(
        is_defect, rng.normal(5 + shift, 1, n), rng.normal(0 + shift, 1, n)
    )


def test_reference_hits_the_requested_prevalence(calibration) -> None:
    scores, labels = calibration
    for target in (0.01, 0.05, 0.30):
        ref = prevalence_matched_reference(scores, labels, target, size=20_000)
        # Classes are separated at ~2.5, so thresholding there recovers the mixture.
        assert (ref > 2.5).mean() == pytest.approx(target, abs=0.01)


def test_no_alert_on_a_healthy_low_prevalence_line(calibration) -> None:
    """The bug: this used to alert every time. A line running exactly as calibrated, just
    at realistic prevalence, must read as stable."""
    scores, labels = calibration
    for prevalence in (0.01, 0.03, 0.08):
        ref = prevalence_matched_reference(scores, labels, prevalence)
        result = detect_drift(ref, _live_stream(prevalence))
        assert not result.alert, f"false drift alarm at prevalence {prevalence}"
        assert result.severity == "stable"


def test_raw_calibration_reference_would_have_false_alarmed(calibration) -> None:
    """Pins the reason the fix is needed: without matching, a healthy line trips the alarm.
    If this ever stops holding, the fix is no longer load-bearing and can be revisited."""
    scores, _ = calibration
    result = detect_drift(scores, _live_stream(0.03))
    assert result.alert
    assert result.psi > 1.0


def test_genuine_score_drift_is_still_caught(calibration) -> None:
    """The fix must not blunt the detector: a real shift in the scores themselves — new
    lighting, a dirty lens — still has to trip it."""
    scores, labels = calibration
    ref = prevalence_matched_reference(scores, labels, 0.03)
    result = detect_drift(ref, _live_stream(0.03, shift=1.5))
    assert result.alert
    assert result.severity == "significant"


def test_prevalence_mismatch_is_still_caught(calibration) -> None:
    """A line whose defect rate has genuinely moved far from the assumed one is also worth
    flagging — the projected workload and per-unit figures are derived from it."""
    scores, labels = calibration
    ref = prevalence_matched_reference(scores, labels, 0.03)
    result = detect_drift(ref, _live_stream(0.40))
    assert result.alert


def test_single_class_calibration_falls_back_rather_than_crashing() -> None:
    scores = np.random.default_rng(0).normal(0, 1, 100)
    labels = np.zeros(100, dtype=int)
    ref = prevalence_matched_reference(scores, labels, 0.05)
    assert np.array_equal(ref, scores)


def test_reference_is_deterministic(calibration) -> None:
    scores, labels = calibration
    a = prevalence_matched_reference(scores, labels, 0.05, seed=3)
    b = prevalence_matched_reference(scores, labels, 0.05, seed=3)
    assert np.array_equal(a, b)
