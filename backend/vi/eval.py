"""Detection quality metrics.

Two families, answering different questions:

* **Ranking quality** (AUROC, average precision) -- is the score any good at all? Useful
  for comparing backbones and objects, but threshold-free, so it says nothing about
  whether the gate is safe.
* **Localisation** (pixel AUROC, PRO) -- does the heatmap point at the actual defect?
  This is what determines whether the review queue speeds a human up or misleads them.

The operational question -- how much can be automated at what risk -- is answered by
:mod:`vi.policy`, not here. Keeping the two apart matters: a model with excellent AUROC can
still be unusable as a gate if the score distributions overlap where it counts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True, slots=True)
class ImageMetrics:
    auroc: float
    average_precision: float
    n_normal: int
    n_defect: int

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PixelMetrics:
    auroc: float
    pro: float
    n_images: int

    def as_dict(self) -> dict:
        return asdict(self)


def image_metrics(scores: np.ndarray, labels: np.ndarray) -> ImageMetrics:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    n_defect = int(labels.sum())
    n_normal = int(labels.size - n_defect)
    if n_defect == 0 or n_normal == 0:
        return ImageMetrics(float("nan"), float("nan"), n_normal, n_defect)
    return ImageMetrics(
        auroc=float(roc_auc_score(labels, scores)),
        average_precision=float(average_precision_score(labels, scores)),
        n_normal=n_normal,
        n_defect=n_defect,
    )


def pixel_metrics(
    anomaly_maps: list[np.ndarray],
    masks: list[np.ndarray],
    *,
    n_thresholds: int = 100,
    max_pixels: int = 2_000_000,
    seed: int = 0,
) -> PixelMetrics:
    """Pixel AUROC and PRO over anomalous images.

    PRO (Per-Region Overlap) averages recall *per connected defect region* rather than per
    pixel. That difference is the point: pixel AUROC is dominated by large defects, so a
    detector that finds one big scratch and misses ten small pores can still score well.
    PRO weights every defect equally, which is closer to what a quality engineer means by
    "did it find the defects".

    Pixels are subsampled for the AUROC (bounded by ``max_pixels``) because the full set
    runs to hundreds of millions; PRO is computed exactly.
    """
    if not anomaly_maps:
        return PixelMetrics(float("nan"), float("nan"), 0)

    flat_scores: list[np.ndarray] = []
    flat_truth: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    per_image = max(1, max_pixels // max(1, len(anomaly_maps)))

    for amap, mask in zip(anomaly_maps, masks, strict=True):
        s = amap.ravel()
        m = (mask.ravel() > 0).astype(np.uint8)
        if s.size > per_image:
            idx = rng.choice(s.size, per_image, replace=False)
            s, m = s[idx], m[idx]
        flat_scores.append(s)
        flat_truth.append(m)

    truth = np.concatenate(flat_truth)
    auroc = (
        float(roc_auc_score(truth, np.concatenate(flat_scores)))
        if truth.min() != truth.max()
        else float("nan")
    )
    return PixelMetrics(
        auroc=auroc,
        pro=_pro_score(anomaly_maps, masks, n_thresholds=n_thresholds),
        n_images=len(anomaly_maps),
    )


def _pro_score(
    anomaly_maps: list[np.ndarray], masks: list[np.ndarray], *, n_thresholds: int = 100
) -> float:
    """Area under the PRO-vs-FPR curve, integrated to FPR = 0.3 and normalised.

    The 0.3 cap is the convention from the MVTec/VisA literature: performance at high
    false-positive rates is irrelevant to a real deployment, so including it would flatter
    every method equally and discriminate between none.
    """
    from scipy import ndimage

    regions: list[tuple[int, np.ndarray]] = []
    for i, mask in enumerate(masks):
        labelled, n = ndimage.label(mask > 0)
        regions.extend((i, labelled == r) for r in range(1, n + 1))
    if not regions:
        return float("nan")

    all_scores = np.concatenate([a.ravel() for a in anomaly_maps])
    thresholds = np.quantile(all_scores, np.linspace(0.0, 1.0, n_thresholds))
    normal_mask = [~(m > 0) for m in masks]
    n_normal_px = sum(int(m.sum()) for m in normal_mask)

    pros, fprs = [], []
    for t in thresholds:
        pred = [a >= t for a in anomaly_maps]
        pros.append(np.mean([pred[i][reg].mean() for i, reg in regions]))
        fp = sum(int((pred[i] & normal_mask[i]).sum()) for i in range(len(masks)))
        fprs.append(fp / n_normal_px if n_normal_px else 0.0)

    fprs_arr, pros_arr = np.asarray(fprs), np.asarray(pros)
    order = np.argsort(fprs_arr)
    fprs_arr, pros_arr = fprs_arr[order], pros_arr[order]

    cap = 0.3
    keep = fprs_arr <= cap
    if keep.sum() < 2:
        return float("nan")
    return float(np.trapezoid(pros_arr[keep], fprs_arr[keep]) / cap)


def score_histogram(
    scores: np.ndarray, labels: np.ndarray, *, bins: int = 40
) -> dict[str, list[float]]:
    """Class-conditional score histograms sharing one binning.

    Shown on the eval screen behind the threshold bands: the overlap region *is* the
    deferral band, which makes the reason for human review visible at a glance.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    edges = np.histogram_bin_edges(scores, bins=bins)
    normal, _ = np.histogram(scores[labels == 0], bins=edges)
    defect, _ = np.histogram(scores[labels == 1], bins=edges)
    return {
        "bin_edges": edges.tolist(),
        "normal": normal.tolist(),
        "defect": defect.tolist(),
    }
