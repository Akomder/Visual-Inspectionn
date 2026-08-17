"""PatchCore and coreset tests on synthetic data.

Independent of the VisA download: these check the mechanics (does the bank have the right
shape, does an off-manifold patch score higher, does the heatmap point at the right place)
rather than benchmark accuracy, which is what ``run_eval.py`` measures.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vi.models.coreset import greedy_coreset_indices, johnson_lindenstrauss_dim

# --------------------------------------------------------------------------- #
# Coreset
# --------------------------------------------------------------------------- #


def test_coreset_returns_the_requested_count() -> None:
    x = torch.randn(1000, 64)
    for ratio in (0.01, 0.1, 0.5):
        idx = greedy_coreset_indices(x, ratio, seed=0)
        assert idx.numel() == max(1, round(1000 * ratio))
        assert idx.unique().numel() == idx.numel(), "coreset must not repeat points"
        assert idx.max() < 1000


def test_coreset_ratio_of_one_keeps_everything() -> None:
    x = torch.randn(50, 8)
    assert greedy_coreset_indices(x, 1.0).numel() == 50


def test_coreset_rejects_an_invalid_ratio() -> None:
    with pytest.raises(ValueError):
        greedy_coreset_indices(torch.randn(10, 4), 0.0)
    with pytest.raises(ValueError):
        greedy_coreset_indices(torch.randn(10, 4), 1.5)


def test_coreset_is_deterministic_for_a_seed() -> None:
    """The bank must be reproducible: scores, thresholds and every bound downstream are
    conditional on which points were kept."""
    x = torch.randn(500, 32)
    a = greedy_coreset_indices(x, 0.1, seed=7)
    b = greedy_coreset_indices(x, 0.1, seed=7)
    assert torch.equal(a, b)


def test_coreset_covers_sparse_clusters_that_random_sampling_would_miss() -> None:
    """The reason for k-center over random subsampling.

    999 points in one dense blob, 1 far away. Random sampling at 1% keeps the outlier ~1%
    of the time; coverage-based selection must keep it essentially always -- and it is
    exactly such rare-but-normal configurations whose absence from the bank turns them
    into false alarms in production.
    """
    dense = torch.randn(999, 16) * 0.1
    outlier = torch.full((1, 16), 50.0)
    x = torch.cat([dense, outlier])

    idx = greedy_coreset_indices(x, 0.02, seed=0)
    assert 999 in idx.tolist(), "coreset dropped the isolated point"


def test_jl_dimension_grows_with_n_and_shrinks_with_tolerance() -> None:
    assert johnson_lindenstrauss_dim(1000, 0.1) > johnson_lindenstrauss_dim(100, 0.1)
    assert johnson_lindenstrauss_dim(1000, 0.5) < johnson_lindenstrauss_dim(1000, 0.1)


# --------------------------------------------------------------------------- #
# Scoring mechanics
# --------------------------------------------------------------------------- #


@pytest.fixture
def fitted_model():
    """A PatchCore whose bank is set directly, bypassing the backbone.

    Lets the distance/score/heatmap path be tested without downloading ImageNet weights or
    needing real images.
    """
    from vi.config import get_settings
    from vi.features import PatchGrid
    from vi.models.patchcore import PatchCore

    settings = get_settings()
    model = PatchCore(settings)
    torch.manual_seed(0)
    model.bank = torch.randn(200, 32)
    model.grid = PatchGrid(8, 8)
    return model


def test_patch_distances_are_zero_for_bank_members(fitted_model) -> None:
    """Tolerance is 1e-2, not 1e-6: cdist uses the expanded ||a||^2 - 2ab + ||b||^2 form,
    which cancels catastrophically at zero distance in float32. The residual is ~3e-3 and
    is an artifact of the algorithm, not a bug."""
    d = fitted_model._patch_distances(fitted_model.bank[:16]).cpu()
    assert torch.allclose(d, torch.zeros(16), atol=1e-2)


def test_patch_distances_grow_with_distance_from_the_manifold(fitted_model) -> None:
    on = fitted_model.bank[:32]
    off = fitted_model.bank[:32] + 25.0
    assert fitted_model._patch_distances(off).mean() > fitted_model._patch_distances(on).mean()


def test_chunking_does_not_change_distances(fitted_model) -> None:
    """Chunk size is a memory knob, not a numerical one -- lowering it on a smaller card
    must not move any score."""
    patches = torch.randn(500, 32)
    fitted_model.settings.score_chunk = 4096
    full = fitted_model._patch_distances(patches).cpu().clone()
    fitted_model.settings.score_chunk = 37  # deliberately awkward
    chunked = fitted_model._patch_distances(patches).cpu()
    assert torch.allclose(full, chunked, atol=1e-5)


def test_scoring_before_fitting_raises(fitted_model) -> None:
    from vi.models.patchcore import PatchCore

    empty = PatchCore(fitted_model.settings)
    with pytest.raises(RuntimeError, match="not been fitted"):
        empty._patch_distances(torch.randn(4, 32))


def test_anomaly_map_has_image_resolution_and_is_finite(fitted_model) -> None:
    from vi.features import PatchGrid

    grid = PatchGrid(8, 8)
    amap = fitted_model._anomaly_map(torch.rand(64), grid)
    crop = fitted_model.settings.crop_size
    assert amap.shape == (crop, crop)
    assert np.isfinite(amap).all()


def test_anomaly_map_localises_the_hot_patch(fitted_model) -> None:
    """The heatmap must point where the distance was, or the overlay actively misleads
    the reviewer -- worse than showing nothing."""
    from vi.features import PatchGrid

    grid = PatchGrid(8, 8)
    distances = torch.zeros(64)
    distances[2 * 8 + 6] = 10.0  # row 2, col 6

    amap = fitted_model._anomaly_map(distances, grid)
    crop = fitted_model.settings.crop_size
    peak = np.unravel_index(int(amap.argmax()), amap.shape)

    expected_row = int((2 + 0.5) / 8 * crop)
    expected_col = int((6 + 0.5) / 8 * crop)
    assert abs(peak[0] - expected_row) < crop * 0.12
    assert abs(peak[1] - expected_col) < crop * 0.12


def test_image_score_is_finite_for_large_distances(fitted_model) -> None:
    """Regression test: the reweighting exponentiates distances, and a raw exp(d) overflows
    to inf at these magnitudes, silently collapsing every score to zero."""
    from vi.features import PatchGrid

    grid = PatchGrid(4, 4)
    patches = torch.randn(16, 32) * 500.0
    distances = torch.full((16,), 900.0)

    score = fitted_model._image_score(distances, patches, 0, grid)
    assert np.isfinite(score)
    assert score >= 0.0


def test_image_score_increases_with_the_max_distance(fitted_model) -> None:
    from vi.features import PatchGrid

    grid = PatchGrid(4, 4)
    torch.manual_seed(1)
    patches = torch.randn(16, 32)

    scores = [
        fitted_model._image_score(torch.full((16,), d), patches, 0, grid)
        for d in (1.0, 5.0, 20.0)
    ]
    assert scores == sorted(scores)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def test_save_and_load_round_trip(fitted_model, tmp_path) -> None:
    from vi.models.patchcore import PatchCore

    path = tmp_path / "bank.pt"
    fitted_model.save(path)
    loaded = PatchCore.load(path, fitted_model.settings)

    assert torch.equal(loaded.bank, fitted_model.bank)
    assert loaded.grid == fitted_model.grid
    assert path.with_suffix(".json").exists()


def test_load_refuses_a_bank_built_with_a_different_backbone(fitted_model, tmp_path) -> None:
    """Scores from mismatched backbones are not comparable, so the thresholds fitted
    against one would be meaningless applied to the other. Fail loudly."""
    from vi.config import Settings
    from vi.models.patchcore import PatchCore

    path = tmp_path / "bank.pt"
    fitted_model.save(path)

    other = Settings(backbone="resnet18", artifact_root=tmp_path)
    with pytest.raises(ValueError, match="backbone"):
        PatchCore.load(path, other)


def test_save_without_fitting_raises(tmp_path) -> None:
    from vi.config import get_settings
    from vi.models.patchcore import PatchCore

    with pytest.raises(RuntimeError, match="fit"):
        PatchCore(get_settings()).save(tmp_path / "x.pt")
