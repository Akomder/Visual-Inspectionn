"""Heatmap rendering tests.

The overlay is the reviewer's main evidence, so the failure that matters is a map that
looks confident where the model was not — hence the checks on normalisation bounds and on
alpha rising with intensity.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vi.viz import colourise, normalise, save_heatmap_png


def test_normalise_maps_to_the_unit_interval() -> None:
    amap = np.random.default_rng(0).normal(5, 3, (64, 64))
    out = normalise(amap)
    assert out.min() == pytest.approx(0.0)
    assert out.max() == pytest.approx(1.0)


def test_normalise_of_a_flat_map_is_zero_not_nan() -> None:
    """A perfectly uniform map divides by zero range. It must render as 'nothing here',
    not as NaN — and certainly not as a fully saturated overlay."""
    out = normalise(np.full((16, 16), 3.0))
    assert np.isfinite(out).all()
    assert (out == 0).all()


def test_explicit_bounds_make_maps_comparable_between_images() -> None:
    """Per-image scaling stretches whatever noise is present to full range, making a
    flawless unit look as alarming as a defective one. Shared bounds fix that."""
    quiet = np.full((8, 8), 0.1)
    quiet[0, 0] = 0.2
    loud = np.full((8, 8), 0.1)
    loud[0, 0] = 9.0

    assert normalise(quiet).max() == normalise(loud).max()  # per-image: both saturate
    assert normalise(quiet, 0.0, 10.0).max() < normalise(loud, 0.0, 10.0).max()


def test_normalise_clips_values_outside_explicit_bounds() -> None:
    out = normalise(np.array([[-5.0, 15.0]]), 0.0, 10.0)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_colourise_returns_rgba_with_alpha_rising() -> None:
    ramp = np.linspace(0, 1, 128).reshape(8, 16).astype(np.float32)
    rgba = colourise(ramp)

    assert rgba.shape == (8, 16, 4)
    assert rgba.dtype == np.uint8
    # Cool regions stay near-transparent so the part shows through; hot regions read as a
    # call-out.
    assert rgba[..., 3].min() < 20
    assert rgba[..., 3].max() > 230


def test_save_heatmap_writes_a_transparent_png(tmp_path) -> None:
    amap = np.random.default_rng(1).random((32, 32))
    path = save_heatmap_png(amap, tmp_path / "nested" / "h.png")

    assert path.exists()
    with Image.open(path) as img:
        assert img.mode == "RGBA"
        assert img.size == (32, 32)
