"""Tests for ground-truth mask loading.

Regression coverage for a silent failure: VisA stores masks as 0/1 uint8, not the more
common 0/255. Thresholding at >127 zeroed every mask, and because a single-class ground
truth has no AUROC, the pixel metrics came back NaN rather than raising. The whole
localisation evaluation reported nothing and nothing complained.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_eval import _load_mask

from vi.config import get_settings
from vi.eval import pixel_metrics


def _write_mask(path: Path, high_value: int, size: int = 600) -> None:
    """A mask with a filled square at the centre, encoded with the given 'on' value."""
    a = np.zeros((size, size), dtype=np.uint8)
    a[size // 3 : 2 * size // 3, size // 3 : 2 * size // 3] = high_value
    Image.fromarray(a, mode="L").save(path)


@pytest.mark.parametrize("high_value", [1, 255])
def test_both_binary_encodings_load(tmp_path, high_value) -> None:
    """0/1 (VisA) and 0/255 (most other datasets) must both round-trip."""
    path = tmp_path / "mask.png"
    _write_mask(path, high_value)

    crop = get_settings().crop_size
    mask = _load_mask(path, crop)

    assert mask.shape == (crop, crop)
    assert set(np.unique(mask)) <= {0, 1}
    assert mask.sum() > 0, f"mask with on-value {high_value} loaded as entirely background"
    # The square covers a ninth of the frame; centre-crop keeps roughly that.
    assert 0.05 < mask.mean() < 0.5


def test_zero_one_mask_is_not_silently_emptied(tmp_path) -> None:
    """The specific bug, pinned: a >127 threshold on 0/1 data yields an empty mask."""
    path = tmp_path / "visa_style.png"
    _write_mask(path, 1)

    raw = np.asarray(Image.open(path).convert("L"))
    assert (raw > 127).sum() == 0, "precondition: 0/1 data is empty under a >127 threshold"
    assert _load_mask(path, get_settings().crop_size).sum() > 0


def test_empty_ground_truth_yields_nan_not_an_exception() -> None:
    """Why the bug was silent: metrics degrade to NaN rather than raising, so an empty
    mask set produces a clean-looking report full of nothing."""
    amap = np.random.default_rng(0).random((64, 64))
    result = pixel_metrics([amap], [np.zeros((64, 64), dtype=np.uint8)])
    assert np.isnan(result.auroc)


def test_pixel_metrics_are_finite_for_a_real_mask() -> None:
    """A heatmap that peaks on the defect must score well above chance."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:40, 20:40] = 1

    amap = np.random.default_rng(1).random((64, 64)) * 0.1
    amap[20:40, 20:40] += 1.0

    result = pixel_metrics([amap], [mask])
    assert result.auroc > 0.95
    assert 0.0 <= result.pro <= 1.0
