"""Fit and print a decision policy per object, with its full audit record.

    python scripts/fit_policy.py --alpha 0.05 --beta 0.02

Prints, for each object: the thresholds, the evidence behind them, and the same policy
evaluated on the held-out test split. That last block is the one that matters -- if the
realised escape rate there exceeds the certified ceiling, the guarantee is not holding out
of sample and nothing built on top of it is trustworthy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vi.api.service import simulate
from vi.catalog import scored_objects
from vi.config import get_settings


def report(object_name: str, *, alpha: float, beta: float, delta: float, prevalence: float) -> dict:
    fit, _policy, payload = simulate(
        object_name, alpha=alpha, beta=beta, delta=delta, prevalence=prevalence
    )
    cal, hold = payload["calibration"], payload["holdout"]

    print(f"\n=== {object_name} ===")
    print(fit.audit())
    print(
        f"  band: auto-pass < {fit.t_lo:.4g} | defer | auto-reject > {fit.t_hi:.4g}"
        + ("  [DEGENERATE]" if fit.degenerate else "")
    )
    print("\n  calibration (fitted here, so optimistic by construction):")
    _print_projection(cal)

    if hold:
        print("\n  held-out test (never seen by the fit -- this is the real check):")
        _print_projection(hold)
        ceiling = alpha
        observed = hold["escape_rate"]
        if observed is not None:
            verdict = "HOLDS" if observed <= ceiling else "VIOLATED"
            print(f"    guarantee: escape {observed:.4f} vs ceiling {ceiling:.4f}  -> {verdict}")

    if fit.warnings:
        print()
        for w in fit.warnings:
            print(f"  ! {w}")

    return {"object": object_name, **payload}


def _print_projection(p: dict) -> None:
    esc = "n/a" if p["escape_rate"] is None else f"{p['escape_rate']:.4f}"
    scr = "n/a" if p["scrap_rate"] is None else f"{p['scrap_rate']:.4f}"
    print(f"    escape rate  P(pass|defect)  = {esc}  (UCB {p['escape_upper_bound']:.4f})")
    print(f"    scrap rate   P(reject|normal)= {scr}  (UCB {p['scrap_upper_bound']:.4f})")
    print(
        f"    automation {p['automation_rate']:.1%}  defer {p['defer_rate']:.1%}  "
        f"at prevalence {p['prevalence']:.1%}"
    )
    print(
        f"    per 10k units: {p['escapes_per_10k']:.1f} escapes, "
        f"{p['scrapped_good_per_10k']:.1f} good units scrapped, "
        f"{p['reviewers_at_600_uph']:.2f} reviewers at 600 uph"
    )


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objects", default="")
    ap.add_argument("--alpha", type=float, default=s.alpha_escape, help="escape-rate ceiling")
    ap.add_argument("--beta", type=float, default=s.beta_scrap, help="false-scrap ceiling")
    ap.add_argument("--delta", type=float, default=s.delta)
    ap.add_argument("--prevalence", type=float, default=s.prevalence)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    objects = [o.strip() for o in args.objects.split(",") if o.strip()] or scored_objects(s)
    if not objects:
        print(f"No scored objects under {s.scores_dir}. Run scripts/build_model.py first.")
        return 1

    print(
        f"alpha(escape) <= {args.alpha}  beta(scrap) <= {args.beta}  "
        f"delta = {args.delta}  prevalence = {args.prevalence}"
    )
    results = [
        report(
            o, alpha=args.alpha, beta=args.beta, delta=args.delta, prevalence=args.prevalence
        )
        for o in objects
    ]

    out = args.out or (s.artifact_root / "policy_report.json")
    out.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(f"\nReport -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
