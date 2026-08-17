"""Cached score access.

``build_model.py`` scores every cal/test image once and writes an ``.npz`` per object.
Everything above this line -- policy fitting, evaluation, the API, the replay driver --
reads through here rather than invoking the model. That is what lets Policy Studio re-fit
thresholds interactively: changing alpha is a few milliseconds of arithmetic over cached
scores, not a pass over the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from vi.config import Settings, get_settings
from vi.data.visa import Split


@dataclass(frozen=True, slots=True)
class ScoreSet:
    """Scores for one object, aligned arrays throughout."""

    object_name: str
    scores: np.ndarray
    labels: np.ndarray
    uids: np.ndarray
    images: np.ndarray
    splits: np.ndarray

    def subset(self, split: Split | str) -> ScoreSet:
        split_value = split.value if isinstance(split, Split) else split
        mask = self.splits == split_value
        return ScoreSet(
            self.object_name,
            self.scores[mask],
            self.labels[mask],
            self.uids[mask],
            self.images[mask],
            self.splits[mask],
        )

    @property
    def n_defect(self) -> int:
        return int((self.labels == 1).sum())

    @property
    def n_normal(self) -> int:
        return int((self.labels == 0).sum())

    def __len__(self) -> int:
        return int(self.scores.size)


@lru_cache(maxsize=16)
def load_scores(object_name: str, settings: Settings | None = None) -> ScoreSet:
    s = settings or get_settings()
    path = s.scores_dir / f"{object_name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"No cached scores for {object_name!r} at {path}. "
            f"Run: python scripts/build_model.py --objects {object_name}"
        )
    blob = np.load(path, allow_pickle=False)
    return ScoreSet(
        object_name=object_name,
        scores=blob["scores"].astype(float),
        labels=blob["labels"].astype(int),
        uids=blob["uids"].astype(str),
        images=blob["images"].astype(str),
        splits=blob["splits"].astype(str),
    )


def scored_objects(settings: Settings | None = None) -> list[str]:
    s = settings or get_settings()
    if not s.scores_dir.is_dir():
        return []
    return sorted(p.stem for p in s.scores_dir.glob("*.npz"))


def clear_cache() -> None:
    """Drop memoised scores. Call after rescoring, or tests will see stale arrays."""
    load_scores.cache_clear()
