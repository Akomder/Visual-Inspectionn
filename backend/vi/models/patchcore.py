"""PatchCore: nearest-neighbour anomaly detection over a coreset memory bank.

Fit is not training. We push normal images through a frozen backbone, collect patch
embeddings, and keep a coverage-preserving subset. Scoring asks, for each patch of a new
image, how far it is from the nearest normal patch ever seen. Far means anomalous.

Why this rather than a supervised defect classifier: normal units are abundant and defects
are rare with open-ended failure modes. A classifier can only recognise defect types
present in its training set. Modelling the normal manifold means a defect nobody has
catalogued still lands far from it.

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly Detection" (CVPR 2022).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vi.config import Settings, get_settings
from vi.features import FeatureExtractor, PatchGrid, load_image
from vi.models.coreset import greedy_coreset_indices


@dataclass(slots=True)
class ScoreResult:
    """Per-image output: one scalar for the gate, one map for the human."""

    score: float
    anomaly_map: np.ndarray
    """(crop_size, crop_size) float array, upsampled and smoothed from the patch grid."""


class PatchCore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.device = torch.device(self.settings.resolve_device())
        self.bank: torch.Tensor | None = None
        self.grid: PatchGrid | None = None
        self._extractor: FeatureExtractor | None = None

    # ---- lazily built so a loaded bank can be used without touching the backbone ----
    @property
    def extractor(self) -> FeatureExtractor:
        if self._extractor is None:
            self._extractor = FeatureExtractor(self.settings)
        return self._extractor

    # ------------------------------------------------------------------ fit ----
    def fit(self, image_paths: list[Path], *, progress: bool = True) -> PatchCore:
        """Build the memory bank from normal images only."""
        if not image_paths:
            raise ValueError("fit() needs at least one image")

        embeddings, grid = self.extractor.extract_paths(image_paths)
        self.grid = grid

        idx = greedy_coreset_indices(
            embeddings,
            self.settings.coreset_ratio,
            device=self.device,
            seed=self.settings.split_seed,
            progress=progress,
        )
        self.bank = embeddings[idx].contiguous()
        return self

    # ---------------------------------------------------------------- score ----
    @torch.inference_mode()
    def _patch_distances(self, patches: torch.Tensor) -> torch.Tensor:
        """Distance from each patch to its nearest bank entry, chunked to bound VRAM.

        The chunk size is a memory knob, not a numerical one: results are identical for any
        chunking, so it can be lowered freely on a smaller card.
        """
        if self.bank is None:
            raise RuntimeError("PatchCore has not been fitted or loaded")

        bank = self.bank.to(self.device, torch.float32)
        patches = patches.to(self.device, torch.float32)

        out = torch.empty(patches.shape[0], device=self.device)
        step = self.settings.score_chunk
        for start in range(0, patches.shape[0], step):
            chunk = patches[start : start + step]
            out[start : start + chunk.shape[0]] = torch.cdist(chunk, bank).min(dim=1).values
        return out

    @torch.inference_mode()
    def score_batch(self, image_paths: list[Path]) -> list[ScoreResult]:
        patches, grid = self.extractor.extract_paths(image_paths)
        self.grid = self.grid or grid
        n_images = len(image_paths)
        distances = self._patch_distances(patches).reshape(n_images, grid.n_patches)

        results: list[ScoreResult] = []
        for i in range(n_images):
            d = distances[i]
            score = self._image_score(d, patches, i, grid)
            amap = self._anomaly_map(d, grid)
            results.append(ScoreResult(score=score, anomaly_map=amap))
        return results

    def score_image(self, path: Path) -> ScoreResult:
        return self.score_batch([path])[0]

    @torch.inference_mode()
    def _image_score(
        self, distances: torch.Tensor, patches: torch.Tensor, i: int, grid: PatchGrid
    ) -> float:
        """Image score from patch distances, with PatchCore's neighbourhood reweighting.

        A plain max is brittle: one unlucky patch on a legitimate but rare configuration
        drives the whole image. The reweighting asks how *isolated* the winning patch's
        nearest bank entry m* is. Following Roth et al. eq. 7,

            w = 1 - exp(d(q, m*)) / sum_{m in N_b(m*)} exp(d(q, m))

        where N_b(m*) are the b nearest bank entries to m*. If m* sits in a sparse region
        of the bank, the query is far from all of its neighbours too, the ratio approaches
        1/b, and w stays high -- the distance is real. If m* is in a dense region and the
        query is far only from m*, the ratio approaches 1 and w collapses, damping a score
        that reflects thin coverage rather than a defect.
        """
        if self.bank is None:
            raise RuntimeError("PatchCore has not been fitted or loaded")

        max_idx = int(distances.argmax())
        max_dist = float(distances[max_idx])

        b = min(self.settings.reweight_neighbours, self.bank.shape[0])
        if b <= 1:
            return max_dist

        bank = self.bank.to(self.device, torch.float32)
        query = patches[i * grid.n_patches + max_idx].to(self.device, torch.float32).unsqueeze(0)

        # m*: the bank entry that produced this patch's distance.
        nn_idx = int(torch.cdist(query, bank).argmin())
        # N_b(m*): nearest bank entries to m* (itself included, as in the paper).
        neighbour_idx = torch.topk(
            torch.cdist(bank[nn_idx : nn_idx + 1], bank).squeeze(0), b, largest=False
        ).indices
        # Distances from the *query* to those neighbours -- not bank-to-bank distances.
        d_query = torch.cdist(query, bank[neighbour_idx]).squeeze(0)

        # Shift by the minimum before exponentiating: raw exp(d) overflows to inf for the
        # distance magnitudes these embeddings produce, which would silently yield w = 0
        # and collapse every score.
        shifted = torch.exp(d_query - d_query.min())
        w = 1.0 - float(1.0 / shifted.sum())
        return max(0.0, w) * max_dist

    def _anomaly_map(self, distances: torch.Tensor, grid: PatchGrid) -> np.ndarray:
        """Fold patch distances back to image resolution for the reviewer."""
        m = distances.reshape(1, 1, grid.height, grid.width)
        m = F.interpolate(
            m, size=(self.settings.crop_size, self.settings.crop_size),
            mode="bilinear", align_corners=False,
        )
        m = _gaussian_blur(m, self.settings.gaussian_sigma)
        return m.squeeze().cpu().numpy()

    # --------------------------------------------------------------- persist ----
    def save(self, path: Path) -> None:
        if self.bank is None or self.grid is None:
            raise RuntimeError("nothing to save: fit() first")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "bank": self.bank,
                "grid": (self.grid.height, self.grid.width),
                "meta": {
                    "backbone": self.settings.backbone,
                    "layers": list(self.settings.layers),
                    "crop_size": self.settings.crop_size,
                    "coreset_ratio": self.settings.coreset_ratio,
                    "bank_size": int(self.bank.shape[0]),
                    "embed_dim": int(self.bank.shape[1]),
                },
            },
            path,
        )
        path.with_suffix(".json").write_text(
            json.dumps(self.meta(), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path, settings: Settings | None = None) -> PatchCore:
        s = settings or get_settings()
        blob = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(s)
        obj.bank = blob["bank"]
        obj.grid = PatchGrid(*blob["grid"])

        saved = blob.get("meta", {})
        if saved.get("backbone") and saved["backbone"] != s.backbone:
            raise ValueError(
                f"bank at {path} was built with backbone {saved['backbone']!r} but settings "
                f"say {s.backbone!r}; scores would be meaningless. Rebuild or fix config."
            )
        return obj

    def meta(self) -> dict:
        return {
            "backbone": self.settings.backbone,
            "layers": list(self.settings.layers),
            "crop_size": self.settings.crop_size,
            "coreset_ratio": self.settings.coreset_ratio,
            "bank_size": int(self.bank.shape[0]) if self.bank is not None else 0,
            "embed_dim": int(self.bank.shape[1]) if self.bank is not None else 0,
            "grid": [self.grid.height, self.grid.width] if self.grid else None,
            "device": str(self.device),
        }


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur. Smooths patch-grid blockiness out of the heatmap so the
    overlay reads as a region rather than a mosaic."""
    if sigma <= 0:
        return x
    radius = max(1, int(3 * sigma))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=x.device)
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    x = F.conv2d(x, kernel.view(1, 1, 1, -1), padding=(0, radius))
    x = F.conv2d(x, kernel.view(1, 1, -1, 1), padding=(radius, 0))
    return x


__all__ = ["PatchCore", "ScoreResult", "load_image"]
