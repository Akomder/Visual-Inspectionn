"""Generate a synthetic 'demo' object and run the real pipeline over it.

    python scripts/make_demo_data.py

Purpose: exercise PatchCore, scoring, heatmaps and the whole UI without waiting on the
VisA download. The images are procedural — a textured plate with a few fixed features, and
defects introduced as blobs, scratches or missing features — but nothing else is faked.
The same feature extractor, coreset, memory bank and scorer run as on real data, and the
output lands in the same cache format everything downstream reads.

This is a development fixture, not a benchmark. Real numbers come from VisA.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vi.config import get_settings
from vi.eval import image_metrics
from vi.models.patchcore import PatchCore
from vi.viz import save_heatmap_png

OBJECT = "demo"
SIZE = 320


def _plate(rng: np.random.Generator) -> Image.Image:
    """A 'product': brushed-metal plate with four rivets and a printed bar.

    Small per-unit jitter in lighting, texture and rivet position keeps the normal class
    from being trivially identical — without it the memory bank would have nothing to
    generalise over and every real-world nuisance variation would read as a defect.
    """
    base = rng.normal(150, 4, (SIZE, SIZE))
    # brushed texture: horizontal streaks
    base += np.repeat(rng.normal(0, 6, (SIZE, 1)), SIZE, axis=1) * 0.5
    # gentle lighting gradient with a random direction
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    base += 18 * (rng.uniform(-1, 1) * xx + rng.uniform(-1, 1) * yy)

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    draw = ImageDraw.Draw(img)

    for cx, cy in ((70, 70), (250, 70), (70, 250), (250, 250)):
        jx, jy = rng.integers(-3, 4, 2)
        r = 16 + rng.integers(-1, 2)
        draw.ellipse(
            [cx + jx - r, cy + jy - r, cx + jx + r, cy + jy + r],
            fill=(105, 105, 112),
            outline=(80, 80, 88),
            width=2,
        )

    bar_y = 155 + int(rng.integers(-3, 4))
    draw.rectangle([95, bar_y, 225, bar_y + 22], fill=(60, 62, 70))
    return img.filter(ImageFilter.GaussianBlur(0.4))


def _defect(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Introduce one of three defect modes, at a randomised severity.

    Two design points:

    * **Varied modes.** A detector that only ever sees one failure mode in development
      tells you nothing about whether it generalises, which is the whole premise of
      modelling the normal manifold rather than training a defect classifier.
    * **Varied severity.** Severity is drawn so that a good fraction of defects are near
      the visibility limit. Obvious-only defects give a separable problem, AUROC 1.0, and
      an empty deferral band — which would make the review queue untestable and paint a
      flattering picture of a system whose entire purpose is handling the ambiguous cases.
    """
    img = img.copy()
    overlay = Image.new("RGB", img.size)
    draw = ImageDraw.Draw(overlay)
    mask = Image.new("L", img.size, 0)
    mdraw = ImageDraw.Draw(mask)

    # Severity in [0,1]; skewed low so subtle defects dominate.
    sev = float(rng.beta(1.6, 2.6))
    alpha = int(60 + 195 * sev)
    mode = rng.integers(0, 3)

    if mode == 0:  # contamination blob
        cx, cy = rng.integers(60, 260, 2)
        r = int(4 + 12 * sev)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(58, 48, 44))
        mdraw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=alpha)
    elif mode == 1:  # scratch
        x0, y0 = rng.integers(40, 280, 2)
        length = int(25 + 70 * sev)
        angle = rng.uniform(0, 2 * np.pi)
        x1 = int(np.clip(x0 + length * np.cos(angle), 0, SIZE))
        y1 = int(np.clip(y0 + length * np.sin(angle), 0, SIZE))
        width = int(1 + 3 * sev)
        draw.line([x0, y0, x1, y1], fill=(228, 228, 232), width=width)
        mdraw.line([x0, y0, x1, y1], fill=alpha, width=width)
    else:  # rivet damage: partially to fully missing
        cx, cy = [(70, 70), (250, 70), (70, 250), (250, 250)][int(rng.integers(0, 4))]
        r = 17
        start = rng.uniform(0, 360)
        extent = 60 + 300 * sev
        draw.pieslice(
            [cx - r, cy - r, cx + r, cy + r], start, start + extent, fill=(150, 150, 152)
        )
        mdraw.pieslice([cx - r, cy - r, cx + r, cy + r], start, start + extent, fill=alpha)

    mask = mask.filter(ImageFilter.GaussianBlur(1.2))
    return Image.composite(overlay, img, mask).filter(ImageFilter.GaussianBlur(0.3))


def generate(data_root: Path, counts: dict[str, int], seed: int = 0) -> dict[str, list[tuple]]:
    rng = np.random.default_rng(seed)
    out: dict[str, list[tuple]] = {"train": [], "cal": [], "test": []}

    def write(split: str, kind: str, idx: int) -> None:
        img = _plate(rng)
        if kind == "anomaly":
            img = _defect(img, rng)
        sub = "Anomaly" if kind == "anomaly" else "Normal"
        rel = f"{OBJECT}/Data/Images/{sub}/{split}_{idx:04d}.JPG"
        path = data_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, "JPEG", quality=92)
        out[split].append((rel, 1 if kind == "anomaly" else 0))

    for i in range(counts["train"]):
        write("train", "normal", i)
    for split in ("cal", "test"):
        for i in range(counts[f"{split}_normal"]):
            write(split, "normal", i)
        for i in range(counts[f"{split}_anomaly"]):
            write(split, "anomaly", i)
    return out


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=int, default=180)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    s.ensure_dirs()
    counts = {
        "train": args.train,
        "cal_normal": 70,
        "cal_anomaly": 70,
        "test_normal": 30,
        "test_anomaly": 30,
    }

    print(f"device={s.resolve_device()}  backbone={s.backbone}")
    print(f"generating synthetic images under {s.data_root}")
    splits = generate(s.data_root, counts)
    print(f"  train {len(splits['train'])}  cal {len(splits['cal'])}  test {len(splits['test'])}")

    bank_path = s.banks_dir / f"{OBJECT}.pt"
    model = PatchCore(s)
    if bank_path.exists() and not args.force:
        print(f"  loading existing bank {bank_path.name}")
        model = PatchCore.load(bank_path, s)
    else:
        print("  fitting memory bank on normals only…")
        model.fit([s.data_root / rel for rel, _ in splits["train"]])
        model.save(bank_path)
        print(f"  bank {model.bank.shape[0]:,} x {model.bank.shape[1]}")

    evaluate = [(rel, y, split) for split in ("cal", "test") for rel, y in splits[split]]
    scores = np.empty(len(evaluate))
    for start in range(0, len(evaluate), s.batch_size):
        chunk = evaluate[start : start + s.batch_size]
        results = model.score_batch([s.data_root / rel for rel, _, _ in chunk])
        for j, ((rel, _, _), res) in enumerate(zip(chunk, results, strict=True)):
            scores[start + j] = res.score
            uid = f"{OBJECT}/{Path(rel).parent.name}/{Path(rel).stem}"
            save_heatmap_png(res.anomaly_map, s.heatmaps_dir / f"{uid.replace('/', '__')}.png")
        print(f"\r  scoring {min(start + s.batch_size, len(evaluate))}/{len(evaluate)}", end="")
    print()

    labels = np.array([y for _, y, _ in evaluate], dtype=int)
    np.savez_compressed(
        s.scores_dir / f"{OBJECT}.npz",
        scores=scores,
        labels=labels,
        uids=np.array([f"{OBJECT}/{Path(r).parent.name}/{Path(r).stem}" for r, _, _ in evaluate]),
        images=np.array([r for r, _, _ in evaluate]),
        splits=np.array([sp for _, _, sp in evaluate]),
    )

    m = image_metrics(scores, labels)
    print(f"\n  image AUROC {m.auroc:.4f}   AP {m.average_precision:.4f}")
    print(f"  normal  mean score {scores[labels == 0].mean():.3f}")
    print(f"  defect  mean score {scores[labels == 1].mean():.3f}")

    summary_path = s.artifact_root / "build_summary.json"
    existing = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
    )
    existing = [e for e in existing if e["object"] != OBJECT]
    existing.append({"object": OBJECT, **m.as_dict(), "model": model.meta()})
    summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\n  scores -> {s.scores_dir / f'{OBJECT}.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
