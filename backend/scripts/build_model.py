"""Build a PatchCore memory bank per object, then score every cal/test image.

    python scripts/build_model.py --objects candle,capsules,pcb1

Scores are written once to ``artifact_root/scores/<object>.npz`` and heatmaps to
``artifact_root/heatmaps/``. Everything downstream -- policy fitting, evaluation, the API,
the line replay -- reads those files rather than re-running the model, so a threshold can
be re-fitted in milliseconds instead of re-scoring the dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vi.config import get_settings
from vi.data.visa import Sample, Split, available_objects, load_samples
from vi.eval import image_metrics
from vi.models.patchcore import PatchCore
from vi.viz import save_heatmap_png


def build_one(object_name: str, *, force: bool = False, render: bool = True) -> dict:
    s = get_settings()
    s.ensure_dirs()

    bank_path = s.banks_dir / f"{object_name}.pt"
    score_path = s.scores_dir / f"{object_name}.npz"

    train = load_samples(object_name, Split.TRAIN)
    evaluate: list[Sample] = [
        *load_samples(object_name, Split.CAL),
        *load_samples(object_name, Split.TEST),
    ]
    print(f"\n=== {object_name} ===")
    print(f"  train {len(train)} normals | cal+test {len(evaluate)} images")

    model = PatchCore(s)
    if bank_path.exists() and not force:
        print(f"  loading existing bank {bank_path.name}")
        model = PatchCore.load(bank_path, s)
    else:
        t0 = time.perf_counter()
        model.fit([smp.image_path(s) for smp in train])
        model.save(bank_path)
        print(
            f"  bank: {model.bank.shape[0]:,} x {model.bank.shape[1]} "
            f"in {time.perf_counter() - t0:.1f}s -> {bank_path.name}"
        )

    if score_path.exists() and not force:
        print(f"  scores already present ({score_path.name}); pass --force to rescore")
        blob = np.load(score_path, allow_pickle=True)
        return _summary(object_name, blob["scores"], blob["labels"], model)

    t0 = time.perf_counter()
    scores = np.empty(len(evaluate), dtype=float)
    bs = s.batch_size
    for start in range(0, len(evaluate), bs):
        chunk = evaluate[start : start + bs]
        results = model.score_batch([smp.image_path(s) for smp in chunk])
        for j, (smp, res) in enumerate(zip(chunk, results, strict=True)):
            scores[start + j] = res.score
            if render:
                save_heatmap_png(res.anomaly_map, s.heatmaps_dir / f"{_stem(smp)}.png")
        print(f"\r  scoring {min(start + bs, len(evaluate))}/{len(evaluate)}", end="")
    elapsed = time.perf_counter() - t0
    print(f"\r  scored {len(evaluate)} images in {elapsed:.1f}s "
          f"({1000 * elapsed / len(evaluate):.0f} ms/image)")

    labels = np.array([smp.y for smp in evaluate], dtype=int)
    np.savez_compressed(
        score_path,
        scores=scores,
        labels=labels,
        uids=np.array([smp.uid for smp in evaluate]),
        images=np.array([smp.image for smp in evaluate]),
        splits=np.array([smp.split.value for smp in evaluate]),
    )
    return _summary(object_name, scores, labels, model)


def _stem(sample: Sample) -> str:
    return sample.uid.replace("/", "__")


def _summary(object_name: str, scores: np.ndarray, labels: np.ndarray, model: PatchCore) -> dict:
    m = image_metrics(scores, labels)
    print(f"  image AUROC {m.auroc:.4f} | AP {m.average_precision:.4f}")
    return {"object": object_name, **m.as_dict(), "model": model.meta()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objects", default="", help="comma-separated; default = configured set")
    ap.add_argument("--force", action="store_true", help="rebuild banks and rescore")
    ap.add_argument("--no-heatmaps", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    requested = [o.strip() for o in args.objects.split(",") if o.strip()] or list(s.objects)

    present = set(available_objects(s))
    missing = [o for o in requested if o not in present]
    if missing:
        print(f"Not found under {s.data_root}: {', '.join(missing)}")
        print("Run scripts/download_visa.py first.")
        return 1

    print(f"device={s.resolve_device()}  backbone={s.backbone}  layers={list(s.layers)}")
    if s.resolve_device() == "cpu" and torch.cuda.device_count() == 0:
        print("NOTE: running on CPU; expect a few minutes per object.")

    summaries = [build_one(o, force=args.force, render=not args.no_heatmaps) for o in requested]

    out = s.artifact_root / "build_summary.json"
    out.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nSummary -> {out}")
    for entry in summaries:
        print(f"  {entry['object']:<12} AUROC={entry['auroc']:.4f}  AP={entry['average_precision']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
