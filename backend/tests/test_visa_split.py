"""Tests for VisA parsing and the cal/test partition.

The risk bounds this system reports are conditional on the calibration set being exactly
what it claims to be. A split that silently drifts between runs would invalidate every
number downstream, so determinism is tested explicitly rather than assumed.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from vi.config import get_settings
from vi.data.visa import (
    ALL_OBJECTS,
    Label,
    Split,
    generate_cal_test_split,
    load_samples,
    split_counts,
)


@pytest.fixture(scope="module")
def settings():
    return get_settings()


def test_all_twelve_objects_parse(settings) -> None:
    for obj in ALL_OBJECTS:
        samples = load_samples(obj, settings=settings)
        assert samples, f"no samples for {obj}"
        assert {s.object_name for s in samples} == {obj}


def test_official_counts_match_the_published_dataset(settings) -> None:
    """VisA ships exactly 100 anomalous test images per object. If this drifts, the
    vendored split CSV is not the one we think it is."""
    for obj in ALL_OBJECTS:
        counts = split_counts(obj, settings=settings)
        n_anom = counts.get("cal", {}).get("anomaly", 0) + counts.get("test", {}).get("anomaly", 0)
        assert n_anom == 100, f"{obj}: expected 100 anomalies, got {n_anom}"
        assert counts["train"]["anomaly"] == 0, f"{obj}: train must be normals only"


def test_split_is_a_partition(settings) -> None:
    """Every official test image lands in exactly one of cal/test, and train is untouched."""
    for obj in ALL_OBJECTS:
        samples = load_samples(obj, settings=settings)
        images = [s.image for s in samples]
        assert len(images) == len(set(images)), f"{obj}: duplicate images"

        by_split = {sp: {s.image for s in samples if s.split is sp} for sp in Split}
        assert not (by_split[Split.CAL] & by_split[Split.TEST])
        assert not (by_split[Split.TRAIN] & (by_split[Split.CAL] | by_split[Split.TEST]))


def test_split_is_stratified_by_label(settings) -> None:
    """Both classes must be represented in cal and test at roughly the requested ratio.
    An unstratified split could leave an object with too few calibration defects to
    certify anything."""
    frac = settings.cal_fraction
    for obj in ALL_OBJECTS:
        counts = split_counts(obj, settings=settings)
        for label in ("normal", "anomaly"):
            n_cal = counts["cal"][label]
            n_test = counts["test"][label]
            total = n_cal + n_test
            assert n_cal > 0 and n_test > 0, f"{obj}/{label}: empty split"
            assert n_cal / total == pytest.approx(frac, abs=0.02)


def test_calibration_anomaly_count_is_what_the_bounds_assume(settings) -> None:
    """70% of 100 anomalies == 70 per object. The achievable-floor claim in the policy
    tests is stated for this n, so pin it here."""
    for obj in ALL_OBJECTS:
        assert split_counts(obj, settings=settings)["cal"]["anomaly"] == 70


def test_split_is_deterministic_within_a_process(settings) -> None:
    a = generate_cal_test_split(settings, write=False)
    b = generate_cal_test_split(settings, write=False)
    assert a == b


def test_split_is_deterministic_across_processes() -> None:
    """Regression test for a real bug: seeding from builtin ``hash()`` would have produced
    a different split in every process, because string hashing is salted per interpreter.
    Two subprocesses with different PYTHONHASHSEED values must agree.
    """
    code = (
        "from vi.config import get_settings;"
        "from vi.data.visa import generate_cal_test_split;"
        "d = generate_cal_test_split(get_settings(), write=False);"
        "import hashlib,json;"
        "print(hashlib.sha256(json.dumps({k:v.value for k,v in sorted(d.items())})"
        ".encode()).hexdigest())"
    )
    digests = []
    for seed in ("0", "12345"):
        # Inherit the environment and override only the hash seed. Replacing it wholesale
        # strips SYSTEMROOT and the interpreter fails to start on Windows.
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        digests.append(proc.stdout.strip())
    assert digests[0] == digests[1]


def test_committed_split_file_matches_regeneration(settings) -> None:
    """The CSV in the repo must be the one the current code produces. If this fails,
    either the seed changed or the file is stale -- both invalidate published results."""
    from vi.data.visa import CAL_TEST_SPLIT_CSV, _load_cal_test_split

    on_disk = _load_cal_test_split(settings)
    regenerated = generate_cal_test_split(settings, write=False)
    assert on_disk == regenerated, f"{CAL_TEST_SPLIT_CSV} is stale; delete it to regenerate"


def test_masks_accompany_anomalies_only(settings) -> None:
    for obj in ALL_OBJECTS:
        for s in load_samples(obj, settings=settings):
            if s.label is Label.ANOMALY:
                assert s.mask, f"{s.uid}: anomaly without a mask"
            else:
                assert not s.mask, f"{s.uid}: normal with a mask"


def test_uid_is_unique_across_all_objects(settings) -> None:
    uids = [s.uid for obj in ALL_OBJECTS for s in load_samples(obj, settings=settings)]
    assert len(uids) == len(set(uids))


def test_sample_ordering_is_stable(settings) -> None:
    """Scores are stored as plain arrays aligned to this ordering, so it must not depend
    on filesystem or dict iteration order."""
    first = [s.image for s in load_samples("candle", settings=settings)]
    second = [s.image for s in load_samples("candle", settings=settings)]
    assert first == second == sorted(first)
