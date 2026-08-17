"""Frozen-backbone patch feature extraction.

PatchCore's premise: an ImageNet-pretrained CNN's mid-level features already describe
local texture and structure well enough that "normal" occupies a compact region of feature
space. No training on the target object is required -- which is what makes it viable when
you have only normal units and defects you have never seen.

Layer choice matters. ``layer1`` is too generic (edges, colour) and ``layer4`` too
semantic (object identity) and too coarse spatially. ``layer2 + layer3`` is the standard
compromise: enough abstraction to be robust to nuisance variation, enough resolution to
localise a defect.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from vi.config import Settings, get_settings

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path: Path, settings: Settings | None = None) -> torch.Tensor:
    """Load and preprocess one image to a CHW float tensor.

    Resize-then-centre-crop (not a direct resize) so aspect ratio is preserved; VisA
    images are not all square and stretching them would deform defects.
    """
    s = settings or get_settings()
    img = Image.open(path).convert("RGB")

    w, h = img.size
    scale = s.image_size / min(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)

    w, h = img.size
    left, top = (w - s.crop_size) // 2, (h - s.crop_size) // 2
    img = img.crop((left, top, left + s.crop_size, top + s.crop_size))

    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


@dataclass(frozen=True, slots=True)
class PatchGrid:
    """Spatial layout of the patch embeddings, needed to fold scores back into a map."""

    height: int
    width: int

    @property
    def n_patches(self) -> int:
        return self.height * self.width


class FeatureExtractor(nn.Module):
    """Frozen backbone producing one embedding vector per spatial patch."""

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__()
        self.settings = settings or get_settings()
        self.device = torch.device(self.settings.resolve_device())

        self.backbone = timm.create_model(
            self.settings.backbone,
            pretrained=True,
            features_only=True,
            out_indices=self._out_indices(),
        )
        self.backbone.eval().to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.pool = nn.AvgPool2d(
            kernel_size=self.settings.patch_pool_kernel,
            stride=1,
            padding=self.settings.patch_pool_kernel // 2,
        )

    def _out_indices(self) -> tuple[int, ...]:
        """Map layer names to timm feature indices (layer1 -> 1, ... layer4 -> 4)."""
        idx = []
        for name in self.settings.layers:
            if not name.startswith("layer"):
                raise ValueError(f"Unsupported layer spec {name!r}; expected e.g. 'layer2'")
            idx.append(int(name.removeprefix("layer")))
        return tuple(sorted(idx))

    @property
    def embed_dim(self) -> int:
        return int(sum(self.backbone.feature_info.channels()))

    @torch.inference_mode()
    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, PatchGrid]:
        """``batch`` is (B, 3, H, W). Returns (B*P, D) patch embeddings and the grid.

        Each feature map is locally average-pooled (3x3, stride 1) before concatenation.
        That pooling is what makes an embedding describe a *neighbourhood* rather than a
        single receptive-field centre, which is what gives PatchCore its tolerance to small
        spatial jitter between otherwise identical units.
        """
        batch = batch.to(self.device, non_blocking=True)
        maps = self.backbone(batch)
        maps = [self.pool(m) for m in maps]

        # Align every map to the finest (first) resolution before concatenating.
        target = maps[0].shape[-2:]
        maps = [
            m if m.shape[-2:] == target else F.interpolate(m, size=target, mode="bilinear",
                                                           align_corners=False)
            for m in maps
        ]
        feats = torch.cat(maps, dim=1)  # (B, D, Hp, Wp)

        b, d, hp, wp = feats.shape
        patches = feats.permute(0, 2, 3, 1).reshape(b * hp * wp, d)
        return patches, PatchGrid(hp, wp)

    @torch.inference_mode()
    def extract_paths(
        self, paths: list[Path], batch_size: int | None = None
    ) -> tuple[torch.Tensor, PatchGrid]:
        """Extract embeddings for a list of image paths, batched."""
        bs = batch_size or self.settings.batch_size
        chunks: list[torch.Tensor] = []
        grid: PatchGrid | None = None
        for start in range(0, len(paths), bs):
            batch = torch.stack(
                [load_image(p, self.settings) for p in paths[start : start + bs]]
            )
            patches, grid = self.forward(batch)
            chunks.append(patches.cpu())
        if grid is None:
            raise ValueError("no images supplied")
        return torch.cat(chunks), grid
