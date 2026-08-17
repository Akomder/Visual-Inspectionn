"""Full evaluation: detection quality plus the operational risk-coverage curve.

    python scripts/run_eval.py --objects candle --pixel

Detection metrics answer "is the score any good"; the risk-coverage curve answers "how much
can be automated at what risk". They are reported separately because a model can look
excellent on the first and be unusable on the second -- AUROC is threshold-free and says
nothing about whether the distributions overlap where the gate has to sit.

``--pixel`` additionally scores anomaly maps against the ground-truth masks. It is slower
(it re-runs the model over the anomalous images) but it is what tells you whether the
heatmap the reviewer sees is pointing at the real defect.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vi.calibrate import achievable_floor
from vi.catalog import load_scores, scored_objects
from vi.config import get_settings
from vi.data.visa import Label, Split, load_samples
from vi.eval import image_metrics, pixel_metrics
from vi.policy import risk_coverage_curve


def evaluate(object_name: str, *, pixel: bool, beta: float, delta: float, prevalence: float) -> dict:
    s = get_settings()
    scoreset = load_scores(object_name)

    print(f"\n=== {object_name} ===")
    overall = image_metrics(scoreset.scores, scoreset.labels)
    print(f"  image AUROC {overall.auroc:.4f}   AP {overall.average_precision:.4f}")

    per_split = {}
    for split in (Split.CAL, Split.TEST):
        sub = scoreset.subset(split)
        m = image_metrics(sub.scores, sub.labels)
        per_split[split.value] = m.as_dict()
        print(
            f"    {split.value:<5} AUROC {m.auroc:.4f}  AP {m.average_precision:.4f}  "
            f"({m.n_normal} normal / {m.n_defect} defect)"
        )

    cal = scoreset.subset(Split.CAL)
    floor = achievable_floor(cal.n_defect, delta)
    print(
        f"  achievable escape floor: {floor:.4f} "
        f"({cal.n_defect} calibration defects at delta={delta}) "
        f"-- no policy can certify below this"
    )

    curve = risk_coverage_curve(
        cal.scores, cal.labels, beta_scrap=beta, delta=delta, prevalence=prevalence
    )
    print("  risk-coverage (calibration):")
    for target in (0.50, 0.70, 0.85, 0.95):
        idx = int(np.argmin(np.abs(np.array(curve["automation_rate"]) - target)))
        print(
            f"    automation {curve['automation_rate'][idx]:5.1%} -> "
            f"escape {curve['escape_rate'][idx]:.4f} "
            f"(UCB {curve['escape_upper_bound'][idx]:.4f})"
        )

    result = {
        "object": object_name,
        "overall": overall.as_dict(),
        "per_split": per_split,
        "achievable_escape_floor": floor,
        "risk_coverage": curve,
    }

    if pixel:
        result["pixel"] = _pixel_eval(object_name, s)
    return result


def _pixel_eval(object_name: str, s) -> dict:
    """Score anomaly maps against ground-truth masks.

    Re-runs the model because anomaly maps are not cached as arrays (only as display PNGs,
    which are normalised per image and so unusable for metrics).
    """
    from vi.models.patchcore import PatchCore

    bank = s.banks_dir / f"{object_name}.pt"
    if not bank.exists():
        print(f"  (pixel metrics skipped: no bank at {bank})")
        return {}

    anomalies = [
        smp
        for split in (Split.CAL, Split.TEST)
        for smp in load_samples(object_name, split, s)
        if smp.label is Label.ANOMALY
    ]
    if not anomalies:
        return {}

    model = PatchCore.load(bank, s)
    maps, masks = [], []
    for start in range(0, len(anomalies), s.batch_size):
        chunk = anomalies[start : start + s.batch_size]
        results = model.score_batch([smp.image_path(s) for smp in chunk])
        for smp, res in zip(chunk, results, strict=True):
            mask_path = smp.mask_path(s)
            if mask_path is None or not mask_path.exists():
                continue
            mask = _load_mask(mask_path, s.crop_size)
            maps.append(res.anomaly_map)
            masks.append(mask)
        print(f"\r  pixel eval {min(start + s.batch_size, len(anomalies))}/{len(anomalies)}", end="")

    pm = pixel_metrics(maps, masks)
    print(f"\r  pixel AUROC {pm.auroc:.4f}   PRO {pm.pro:.4f}   ({pm.n_images} images)")
    return pm.as_dict()


def _load_mask(path: Path, crop: int) -> np.ndarray:
    """Match the image preprocessing exactly -- resize short side then centre-crop.

    Nearest-neighbour, never bilinear: interpolating a binary mask invents partial-defect
    pixels at every boundary, which would quietly inflate the pixel metrics.

    Threshold is ``> 0``, not ``> 127``. VisA stores masks as 0/1 uint8 rather than the
    more common 0/255, so a mid-range threshold silently zeroes every mask -- every metric
    then comes back NaN with no error, because a single-class ground truth has no AUROC.
    ``> 0`` is correct for both encodings.
    """
    m = Image.open(path).convert("L")
    settings = get_settings()
    w, h = m.size
    scale = settings.image_size / min(w, h)
    m = m.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.NEAREST)
    w, h = m.size
    left, top = (w - crop) // 2, (h - crop) // 2
    m = m.crop((left, top, left + crop, top + crop))
    return (np.asarray(m) > 0).astype(np.uint8)


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objects", default="")
    ap.add_argument("--pixel", action="store_true", help="also compute pixel AUROC and PRO")
    ap.add_argument("--beta", type=float, default=s.beta_scrap)
    ap.add_argument("--delta", type=float, default=s.delta)
    ap.add_argument("--prevalence", type=float, default=s.prevalence)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    objects = [o.strip() for o in args.objects.split(",") if o.strip()] or scored_objects(s)
    if not objects:
        print(f"No scored objects under {s.scores_dir}. Run scripts/build_model.py first.")
        return 1

    results = [
        evaluate(
            o,
            pixel=args.pixel,
            beta=args.beta,
            delta=args.delta,
            prevalence=args.prevalence,
        )
        for o in objects
    ]

    out = args.out or (s.artifact_root / "eval_report.json")
    out.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(f"\nReport -> {out}")

    print("\n  object        AUROC      AP    escape floor")
    for r in results:
        print(
            f"  {r['object']:<12} {r['overall']['auroc']:.4f}  "
            f"{r['overall']['average_precision']:.4f}  {r['achievable_escape_floor']:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
