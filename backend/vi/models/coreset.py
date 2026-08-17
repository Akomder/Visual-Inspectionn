"""Greedy k-center coreset subsampling.

A memory bank of every patch from every training image is both too large to search and
highly redundant -- neighbouring patches of a uniform background are near-duplicates.
Coreset selection keeps a small subset that preserves *coverage* of the feature manifold:
it repeatedly picks the point furthest from everything already chosen.

Random subsampling would be far cheaper but would sample proportionally to density,
under-representing exactly the rare-but-normal configurations (an edge, a corner, a
legitimate print variation) whose absence from the bank turns them into false alarms.

The projection is Johnson-Lindenstrauss: distances are approximately preserved, which is
all the *argmax* in the greedy step needs, at a fraction of the cost in high dimensions.
"""

from __future__ import annotations

import torch


def johnson_lindenstrauss_dim(n_samples: int, eps: float = 0.1) -> int:
    """Target dimension preserving pairwise distances within (1 +/- eps).

    The standard bound, 4 log(n) / (eps^2/2 - eps^3/3).
    """
    denom = eps**2 / 2.0 - eps**3 / 3.0
    import math

    return max(1, int(4.0 * math.log(max(n_samples, 2)) / denom))


@torch.inference_mode()
def greedy_coreset_indices(
    embeddings: torch.Tensor,
    ratio: float,
    *,
    device: torch.device | str = "cpu",
    projection_eps: float = 0.9,
    seed: int = 0,
    progress: bool = False,
) -> torch.Tensor:
    """Indices of a greedy k-center coreset covering ``embeddings``.

    ``embeddings`` is (N, D). Returns ``ceil(N * ratio)`` indices into it.

    Cost is O(N * k) distance evaluations, done incrementally: we keep a running vector of
    each point's distance to the nearest selected centre and update it with one (N, D) x
    (D,) distance computation per pick, rather than recomputing an (N, k) matrix.

    ``projection_eps`` defaults to 0.9 -- loose by JL standards, but PatchCore only needs
    the *ranking* of distances to survive, and the resulting ~128 dims make the sweep
    roughly an order of magnitude cheaper than the full 1536.
    """
    if not 0 < ratio <= 1:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")

    n = embeddings.shape[0]
    k = max(1, int(round(n * ratio)))
    if k >= n:
        return torch.arange(n)

    device = torch.device(device)
    x = embeddings.to(device, dtype=torch.float32)

    target_dim = min(johnson_lindenstrauss_dim(n, projection_eps), x.shape[1])
    if target_dim < x.shape[1]:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        proj = torch.randn(x.shape[1], target_dim, generator=generator) / (target_dim**0.5)
        x = x @ proj.to(device)

    # Start from the point nearest the centroid: a deterministic, well-centred seed that
    # avoids anchoring the whole selection on an outlier.
    centroid = x.mean(dim=0, keepdim=True)
    start = int(torch.cdist(centroid, x).argmin())

    selected = torch.empty(k, dtype=torch.long, device=device)
    selected[0] = start
    min_dist = torch.cdist(x[start : start + 1], x).squeeze(0)

    iterator = range(1, k)
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc="coreset", unit="pt")

    for i in iterator:
        nxt = int(min_dist.argmax())
        selected[i] = nxt
        d = torch.cdist(x[nxt : nxt + 1], x).squeeze(0)
        min_dist = torch.minimum(min_dist, d)

    return selected.cpu()
