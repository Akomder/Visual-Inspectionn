"""Central configuration.

Everything that varies between machines or experiments lives here, so switching
CPU<->GPU or resnet18<->wide_resnet50_2 is a config change rather than a code change.

Note on paths: the source tree lives under OneDrive, which must not hold the ~9GB
dataset or the generated artifacts (memory banks, heatmap PNGs, SQLite). Those go to
ARTIFACT_ROOT / DATA_ROOT, which default outside the synced folder.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VI_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- paths -------------------------------------------------------------
    data_root: Path = Path("C:/data/visual-inspection/VisA")
    """Extracted VisA dataset root (the directory containing candle/, capsules/, ...)."""

    artifact_root: Path = Path("C:/data/visual-inspection/artifacts")
    """Memory banks, rendered heatmaps, scores, SQLite DB."""

    split_dir: Path = REPO_ROOT / "backend" / "vi" / "data" / "splits"
    """Committed split CSVs. Lives in the repo on purpose: splits must be reproducible."""

    # ---- model -------------------------------------------------------------
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    backbone: str = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    image_size: int = 256
    crop_size: int = 224
    patch_pool_kernel: int = 3
    coreset_ratio: float = 0.01
    knn_k: int = 1
    reweight_neighbours: int = 9
    """PatchCore's `b` — neighbourhood size for the image-score reweighting."""
    gaussian_sigma: float = 4.0
    batch_size: int = 8
    score_chunk: int = 4096
    """Patches per cdist chunk. Tuned for 6GB VRAM; lower it if you OOM."""

    # ---- data --------------------------------------------------------------
    objects: tuple[str, ...] = ("candle", "capsules", "pcb1")
    cal_fraction: float = 0.70
    split_seed: int = 20240817

    # ---- policy defaults ---------------------------------------------------
    alpha_escape: float = 0.05
    """Ceiling on P(auto-pass | defect)."""
    beta_scrap: float = 0.02
    """Ceiling on P(auto-reject | normal)."""
    delta: float = 0.05
    """Confidence level for the Clopper-Pearson upper bounds."""
    prevalence: float = 0.03
    """Assumed defect rate on the line. Used for reporting only, never for fitting."""

    @field_validator("data_root", "artifact_root", "split_dir", mode="before")
    @classmethod
    def _expand(cls, v: str | Path) -> Path:
        return Path(v).expanduser()

    @property
    def banks_dir(self) -> Path:
        return self.artifact_root / "banks"

    @property
    def scores_dir(self) -> Path:
        return self.artifact_root / "scores"

    @property
    def heatmaps_dir(self) -> Path:
        return self.artifact_root / "heatmaps"

    @property
    def db_path(self) -> Path:
        return self.artifact_root / "inspection.db"

    @property
    def db_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.db_path.as_posix()}"

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def ensure_dirs(self) -> None:
        for d in (self.artifact_root, self.banks_dir, self.scores_dir, self.heatmaps_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
