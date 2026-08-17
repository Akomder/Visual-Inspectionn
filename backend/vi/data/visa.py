"""VisA dataset access and the three-way split.

VisA's official ``1cls`` split gives train (normals only) and test (normals + anomalies).
We need a third set: thresholds fitted on data are not honest when evaluated on that same
data. So the official test set is partitioned into ``cal`` (fit thresholds) and ``test``
(honest evaluation + line replay).

That partition is generated once, written to a CSV committed to the repo, and read back
thereafter. Regenerating with the same seed must reproduce it exactly -- see
``tests/test_visa_split.py``. This matters because every risk bound the system reports is
conditional on the calibration set being what it claims to be.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from vi.config import Settings, get_settings

OFFICIAL_SPLIT_CSV = "visa_1cls.csv"
CAL_TEST_SPLIT_CSV = "cal_test_split.csv"

ALL_OBJECTS: tuple[str, ...] = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)


class Split(StrEnum):
    TRAIN = "train"
    CAL = "cal"
    TEST = "test"


class Label(StrEnum):
    NORMAL = "normal"
    ANOMALY = "anomaly"

    @property
    def y(self) -> int:
        """Integer label: 1 == defect, matching the convention used throughout scoring."""
        return 1 if self is Label.ANOMALY else 0


@dataclass(frozen=True, slots=True)
class Sample:
    object_name: str
    split: Split
    label: Label
    image: str
    """Path relative to ``settings.data_root``, e.g. ``candle/Data/Images/Normal/0836.JPG``."""
    mask: str | None
    """Relative path to the ground-truth mask, present only for anomalies."""

    @property
    def y(self) -> int:
        return self.label.y

    @property
    def uid(self) -> str:
        """Stable identifier, unique across objects. Used as the DB key and filename stem."""
        return f"{self.object_name}/{Path(self.image).parent.name}/{Path(self.image).stem}"

    def image_path(self, settings: Settings | None = None) -> Path:
        s = settings or get_settings()
        return s.data_root / self.image

    def mask_path(self, settings: Settings | None = None) -> Path | None:
        if not self.mask:
            return None
        s = settings or get_settings()
        return s.data_root / self.mask


# --------------------------------------------------------------------------- #
# Official split
# --------------------------------------------------------------------------- #


def _read_official(settings: Settings) -> list[dict[str, str]]:
    path = settings.split_dir / OFFICIAL_SPLIT_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Missing official VisA split at {path}. It is vendored in the repo; "
            "re-fetch from https://github.com/amazon-science/spot-diff/blob/main/split_csv/1cls.csv"
        )
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _normalise(rel: str) -> str:
    """VisA CSV paths use forward slashes; keep them that way so uids are OS-independent."""
    return rel.strip().replace("\\", "/")


def _stable_seed(*parts: object) -> int:
    """Process-stable 64-bit seed from arbitrary parts."""
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


# --------------------------------------------------------------------------- #
# cal / test partition
# --------------------------------------------------------------------------- #


def generate_cal_test_split(
    settings: Settings | None = None, *, write: bool = True
) -> dict[str, Split]:
    """Partition the official test set into cal/test, stratified by (object, label).

    Determinism comes from sorting each stratum by image path before applying a seeded
    permutation -- never from dict or filesystem ordering, which are not stable.

    Returns a mapping from image path to the assigned split.
    """
    s = settings or get_settings()
    rows = _read_official(s)

    strata: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        if row["split"] != "test":
            continue
        strata.setdefault((row["object"], row["label"]), []).append(_normalise(row["image"]))

    assignment: dict[str, Split] = {}
    for key in sorted(strata):
        images = sorted(strata[key])  # stable order before the seeded shuffle
        # Distinct stream per stratum so adding an object cannot perturb the others.
        # blake2b, not hash(): builtin hash is salted per process (PYTHONHASHSEED) and
        # would silently give a different split on every run.
        rng = np.random.default_rng(_stable_seed(s.split_seed, *key))
        order = rng.permutation(len(images))
        n_cal = round(len(images) * s.cal_fraction)
        for rank, idx in enumerate(order):
            assignment[images[idx]] = Split.CAL if rank < n_cal else Split.TEST

    if write:
        out = s.split_dir / CAL_TEST_SPLIT_CSV
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["image", "split"])
            for image in sorted(assignment):
                w.writerow([image, assignment[image].value])
    return assignment


def _load_cal_test_split(settings: Settings) -> dict[str, Split]:
    path = settings.split_dir / CAL_TEST_SPLIT_CSV
    if not path.exists():
        return generate_cal_test_split(settings, write=True)
    with path.open(newline="", encoding="utf-8") as fh:
        return {row["image"]: Split(row["split"]) for row in csv.DictReader(fh)}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def load_samples(
    object_name: str,
    split: Split | None = None,
    settings: Settings | None = None,
) -> list[Sample]:
    """All samples for an object, optionally restricted to one split.

    Ordering is deterministic (sorted by image path) so downstream arrays of scores can be
    compared across runs without carrying an index around.
    """
    s = settings or get_settings()
    if object_name not in ALL_OBJECTS:
        raise ValueError(f"Unknown VisA object {object_name!r}. Expected one of {ALL_OBJECTS}.")

    cal_test = _load_cal_test_split(s)
    out: list[Sample] = []
    for row in _read_official(s):
        if row["object"] != object_name:
            continue
        image = _normalise(row["image"])
        if row["split"] == "train":
            row_split = Split.TRAIN
        else:
            try:
                row_split = cal_test[image]
            except KeyError as exc:  # pragma: no cover - only on a corrupted split file
                raise KeyError(
                    f"{image} is in the official test set but absent from "
                    f"{CAL_TEST_SPLIT_CSV}. Delete that file to regenerate it."
                ) from exc
        if split is not None and row_split is not split:
            continue
        mask = _normalise(row["mask"]) if row.get("mask") else None
        out.append(
            Sample(
                object_name=row["object"],
                split=row_split,
                label=Label(row["label"]),
                image=image,
                mask=mask or None,
            )
        )
    out.sort(key=lambda smp: smp.image)
    return out


def split_counts(object_name: str, settings: Settings | None = None) -> dict[str, dict[str, int]]:
    """Per-split normal/anomaly counts. The calibration counts here are what bound the
    tightest risk the system can honestly certify for this object."""
    counts: dict[str, dict[str, int]] = {}
    for smp in load_samples(object_name, settings=settings):
        counts.setdefault(smp.split.value, {"normal": 0, "anomaly": 0})[smp.label.value] += 1
    return counts


def available_objects(settings: Settings | None = None) -> list[str]:
    """Objects whose image directories are actually present on disk."""
    s = settings or get_settings()
    return [o for o in ALL_OBJECTS if (s.data_root / o / "Data" / "Images").is_dir()]
