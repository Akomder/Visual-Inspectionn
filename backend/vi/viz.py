"""Heatmap rendering for the review queue.

Rendered once at score time and served as static PNGs -- never recomputed per request.

Colour choice is a usability decision, not decoration. The map is drawn with a
perceptually uniform ramp (inferno) so that equal steps in anomaly score look like equal
steps to the eye; a rainbow ramp invents banding that reads as structure the model never
found. Low scores fade to transparent so the underlying product stays visible: the
inspector needs to judge the part, not the overlay.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# inferno, subsampled to 32 control points and linearly interpolated. Inlined rather than
# pulling in matplotlib's colormap machinery on the serving path.
_INFERNO = np.array(
    [
        (0, 0, 4), (4, 3, 19), (11, 7, 37), (21, 11, 57), (34, 12, 76), (48, 10, 91),
        (62, 9, 102), (75, 12, 107), (88, 21, 110), (100, 26, 110), (113, 31, 110),
        (125, 36, 108), (137, 41, 105), (150, 46, 100), (162, 52, 94), (174, 58, 87),
        (186, 65, 78), (196, 74, 69), (207, 84, 59), (216, 95, 48), (224, 107, 37),
        (231, 120, 25), (237, 133, 14), (242, 147, 6), (245, 162, 8), (247, 177, 21),
        (247, 193, 43), (246, 208, 71), (244, 223, 105), (243, 237, 145), (247, 249, 189),
        (252, 255, 164),
    ],
    dtype=np.float32,
)


def normalise(amap: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Scale a map to [0, 1].

    Defaults to per-image min/max, which maximises visible contrast for the reviewer. Pass
    explicit bounds (e.g. the object's global score range) when heatmaps must be comparable
    *between* images -- per-image scaling makes a flawless unit look as alarming as a
    defective one, since it stretches whatever noise is present to full range.
    """
    lo = float(amap.min() if vmin is None else vmin)
    hi = float(amap.max() if vmax is None else vmax)
    if hi <= lo:
        return np.zeros_like(amap, dtype=np.float32)
    return np.clip((amap - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def colourise(amap01: np.ndarray) -> np.ndarray:
    """Map [0,1] to RGBA uint8 with alpha rising with intensity."""
    idx = amap01 * (len(_INFERNO) - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(_INFERNO) - 1)
    frac = (idx - lo)[..., None]
    rgb = _INFERNO[lo] * (1 - frac) + _INFERNO[hi] * frac

    # Alpha ramps quadratically: cool regions stay nearly clear so the part shows through,
    # while hot regions become opaque enough to read as a call-out.
    alpha = np.clip(amap01**1.5, 0.0, 1.0) * 255.0
    return np.concatenate([rgb, alpha[..., None]], axis=-1).astype(np.uint8)


def save_heatmap_png(
    amap: np.ndarray,
    path: Path,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    """Write a transparent RGBA heatmap the frontend composites over the source image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colourise(normalise(amap, vmin, vmax)), mode="RGBA").save(path, "PNG")
    return path


def save_thumbnail(src: Path, dst: Path, size: int = 128) -> Path:
    """Small square thumbnail for the Line Monitor strip."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    img.resize((size, size), Image.BILINEAR).save(dst, "JPEG", quality=82)
    return dst
