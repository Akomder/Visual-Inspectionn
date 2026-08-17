# Visual Inspection with Selective Automation

## What this is

A quality-control system for a production line. A camera photographs each unit; the
system scores the photo for anomaly and then makes one of three decisions per unit:

- **auto-pass** — ship it, no human involved
- **auto-reject** — scrap it, no human involved
- **defer** — send it to a human inspector

The point of the project is not "detect defects" (that part is a known recipe). The point
is the middle layer: turning a raw anomaly score into a decision you can defend. An
anomaly score on its own is just a number — it doesn't tell you how many defects you're
letting through. The system's job is to pick the two cut-off thresholds (pass-below /
reject-above) so that automation is maximised **subject to a stated, statistically
certified ceiling on the escape rate** (how many real defects get auto-passed) and the
false-scrap rate (how many good units get auto-rejected). It also tells you honestly when
it *can't* certify a tight enough number, instead of quietly pretending it can.

It runs against **VisA** (Visual Anomaly, Amazon Science's `amazon-science/spot-diff`
dataset) — 10,821 real product photos across 12 object categories (candles, capsules,
PCBs, cashews, etc.), each labelled normal/anomalous with pixel-level defect masks.

## What it's for

Think of it as a prototype/reference implementation for a real inspection-line decision
system, the kind you'd deploy behind a camera on an assembly line. It answers three
questions a plant manager actually asks:

1. *Can we automate this camera check, and how much of the line can it clear on its own?*
2. *If we automate, what's the worst-case defect leak rate, with real statistical backing?*
3. *When we can't certify a tight enough number yet (too little data), how do we say so
   instead of shipping a system that lies about its confidence?*

It's not a finished commercial product — no auth, no multi-tenant deployment story — but
every number it reports is real and independently checked (see **Tests** and **Measured
results** below).

---

## How to use it

### 1. Install

Requires Python 3.12+ and Node 18+. A CUDA GPU is optional — it falls back to CPU.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -e "backend[dev]"
```

### 2. Get data

The dataset (~1.9GB) and everything generated from it live **outside** the repo folder —
this repo is under OneDrive, and neither raw images nor generated heatmaps should get
synced there.

```bash
.venv/Scripts/python backend/scripts/download_visa.py --dest C:/data/visual-inspection
```

**No GPU, or don't want to wait on the download?** Skip straight to a synthetic demo
object that exercises the entire real pipeline (memory bank, scoring, heatmaps) in about a
minute:

```bash
.venv/Scripts/python backend/scripts/make_demo_data.py
```

### 3. Build the model and fit a policy

```bash
# Build memory banks and score every calibration/test image (cached to disk)
.venv/Scripts/python backend/scripts/build_model.py --objects candle,capsules,pcb1

# Fit auto-pass/auto-reject thresholds and print the full audit record
.venv/Scripts/python backend/scripts/fit_policy.py --alpha 0.05 --beta 0.02

# Detection-quality metrics + the risk/automation tradeoff curve
.venv/Scripts/python backend/scripts/run_eval.py --pixel
```

### 4. Run it

```bash
# Backend (FastAPI)
.venv/Scripts/python -m uvicorn vi.api.app:app --reload --app-dir backend

# Frontend (React), in a second terminal
cd frontend && npm install && npm run dev
```

Open the frontend, pick an object, go to **Policy Studio** to fit/commit a decision
policy, then **Line Monitor** to start a simulated production run and watch units stream
in and get auto-passed / auto-rejected / deferred live. Deferred units land in the
**Review Queue** for a human to clear (keyboard-driven: `J` pass, `F` defect, `U` undo).

### 5. Run the tests

```bash
.venv/Scripts/python -m pytest backend/tests -v
```

147 tests. The statistical core is checked against an independent implementation (scipy's
binomial CDF), not just against itself, and there's an out-of-sample test that the
certified escape-rate guarantee actually holds on data the thresholds never saw.

---

## What already existed vs. what I built

### Already existed (used, not written)

| Thing | What it is |
|---|---|
| **VisA dataset** | Amazon Science's public anomaly-detection benchmark (`amazon-science/spot-diff`). 10,821 labelled images, 12 objects, pixel masks. I did not create or modify the images/labels. |
| **PatchCore algorithm** | The anomaly-scoring method (Roth et al., *"Towards Total Recall in Industrial Anomaly Detection,"* CVPR 2022) — patch-embedding memory bank + nearest-neighbour distance. This is a known, published technique; I implemented it in-repo from the paper rather than importing a library (`anomalib`, etc.), to keep full control over the scoring internals the policy layer depends on. |
| **WideResNet-50 backbone** | Pretrained ImageNet weights via `timm`, used frozen as a feature extractor. Standard, off-the-shelf. |
| **Clopper–Pearson interval** | A textbook exact confidence-interval method for a binomial proportion. Standard statistics, not novel. |
| **Framework plumbing** | FastAPI, SQLAlchemy, React, Recharts, TanStack Query, Tailwind — all standard libraries, used as intended. |

### What I built

| Piece | What it does |
|---|---|
| **`vi/models/patchcore.py`, `coreset.py`, `features.py`** | The PatchCore pipeline itself: feature extraction, greedy coreset subsampling for the memory bank, chunked nearest-neighbour scoring, anomaly heatmap generation. Written from the paper, not copied from a reference implementation. |
| **`vi/calibrate.py` — the risk-constrained threshold search** | The actual novel contribution. Given a calibration set of scored normal/defective images, it finds the *largest* auto-pass threshold and *smallest* auto-reject threshold such that a Clopper–Pearson upper confidence bound on each error rate still meets a user-specified ceiling (e.g. "escape rate ≤ 5% with 95% confidence"). Uses fixed-sequence testing so there's no correction penalty from scanning many candidate thresholds. Also computes the **achievable floor** — the tightest bound *any* method could certify given how much calibration data exists — and refuses to let the UI request something tighter than the data supports. |
| **`vi/policy.py`** | Applies a fitted policy to a stream of scores/labels and projects the class-conditional risks onto an assumed real-world defect prevalence (VisA's test set is ~50% defective; a real line runs 1–5%, so this conversion matters and is kept explicit rather than silently baked in). |
| **`vi/drift.py`** | Detects when live scores have drifted from the calibration distribution (PSI + KS test), so a policy's certified guarantee can be flagged as stale rather than silently trusted forever. Also measures whether human review verdicts still correlate with score inside the deferred band — i.e. whether the "defer" zone is still doing useful work. |
| **`vi/replay.py` + WebSocket layer** | A simulated production-line replay: streams held-out test images at a configurable rate/prevalence and applies the committed policy live, so the UI has something real to show without a physical camera. |
| **`vi/data/visa.py`** | Parses VisA's official train/test split and derives a third split — calibration vs. held-out test — from the test set, seeded and reproducible, because thresholds fitted and *evaluated* on the same data would be dishonest. |
| **The full React frontend** | Five screens (Line Monitor, Review Queue, Policy Studio, Model & Eval, Audit & Drift), including the keyboard-driven review workflow, the anomaly-heatmap viewer, and the interactive risk/automation tradeoff chart in Policy Studio. |
| **`vi/store/`, `vi/api/`** | Database schema and REST/WebSocket API tying the model, policy, and replay layers together into something you can actually operate. |
| **147 tests** | Including a statistical cross-check of the Clopper–Pearson implementation against scipy, and an end-to-end test that a committed policy's certified guarantee holds on genuinely unseen data. |

**In short:** the anomaly detector is a well-known recipe implemented carefully; the
risk-constrained policy layer, the drift/staleness detection, and the whole operational
system around them are what I designed and built for this project.

---

## What I chose and why

### PatchCore over training a classifier

Defects are rare and their failure modes are open-ended — you can't collect examples of
every way a part can break. A classifier only recognises defect types it's already seen.
PatchCore instead models what "normal" looks like (from abundant normal-only training
images) and flags anything that's far from that manifold. An unseen defect type still
shows up as far-from-normal even though it was never labelled.

### Two thresholds, not one

A single cutoff forces every unit into pass-or-fail. Three zones — auto-pass,
auto-reject, defer — let the system be confident where it's confident and honest where
it isn't, routing only the ambiguous middle to a human.

### Class-conditional risk, not a blended accuracy number

```
R_escape = P(auto-pass | actually defective)     — what the automation lets slip through
R_scrap  = P(auto-reject | actually normal)       — what the automation wrongly throws away
```

VisA's test split is roughly 50% defective; a real production line might be 1–5%
defective. Any metric that blends the two classes (plain accuracy, F1, etc.) changes
value depending on prevalence and wouldn't transfer from the benchmark to a real line.
These two rates don't — they're prevalence-free by construction — so they're what the
policy is actually fit against. Prevalence only enters later, explicitly, when converting
to operational numbers like "escapes per 10,000 units."

### Certified, not just observed

If you calibrate against 70 defective examples and observe zero escapes, the *observed*
escape rate is 0%. But 0/70 is also consistent with a true rate as high as ~4.2% (95%
confidence) — small samples don't earn tight guarantees. The achievable-floor calculation
makes this visible instead of letting a UI slider imply a false level of confidence, and
the policy layer will say "not certifiable" rather than fit a threshold it can't back up.

### Only *blind* human reviews feed back into calibration

If a human reviewer sees the model's own heatmap and score while deciding, their verdict
is partly an echo of the model, not independent evidence. Only reviews done in blind mode
(score/heatmap hidden) count toward tightening the calibration set over time — otherwise
the system could quietly validate itself.

### Policies are immutable audit records

Committing a new policy doesn't overwrite the old one; it supersedes it. Every commit
stores the thresholds *and* the exact ceilings, confidence level, and sample counts that
justified them, so "why did this unit get auto-passed six months ago" has a real answer.

---

## Screens

- **Line Monitor** — live WebSocket feed of units being decided. Automation rate up front,
  observed-escapes-vs-ceiling right beside it (automation rate alone is trivially
  improvable by just taking more risk, so it's never shown without its cost).
- **Review Queue** — where deferred units get human verdicts. Keyboard-first, heatmap
  overlay with blink-compare, sorted most-suspicious-first so an interrupted shift leaves
  the *least* risky units unreviewed.
- **Policy Studio** — drag the risk ceiling and watch the automation rate and
  risk-vs-coverage curve update; the achievable floor is a hard wall you can't drag past.
- **Model & Eval** — detection-quality metrics (AUROC, AP, pixel-level PRO) and score
  histograms with the deferral band overlaid.
- **Audit & Drift** — PSI/KS drift detection against the calibration distribution, plus
  whether human verdicts still agree with the model inside the deferred zone.

---

## Measured results

On a GTX 1660 Ti (6GB), WideResNet-50 `layer2+layer3`, 1% coreset:

| Object   | Image AUROC | AP     | Pixel AUROC | PRO    |
| -------- | ----------- | ------ | ----------- | ------ |
| candle   | 0.9851      | 0.9871 | 0.9747      | 0.8945 |
| pcb1     | 0.9545      | 0.9242 | 0.9898      | 0.8001 |
| capsules | 0.7775      | 0.8735 | 0.9225      | 0.6927 |

Capsules is the known-hardest VisA category. Its pixel AUROC (0.92) is well above its
image AUROC (0.78) — the heatmap finds the defects even though whole-image scoring can't
rank them cleanly, which is exactly the case where the review queue earns its keep and
automation shouldn't.

At δ=0.05 and 3% assumed real-world prevalence:

| Object   | α=0.05 automation | α=0.20 automation | held-out escapes |
| -------- | ------------------ | ------------------ | ----------------- |
| candle   | 67%                 | 100% (flagged degenerate) | 0 / 30      |
| pcb1     | 34%                 | 96%                 | 0 / 30            |
| capsules | 1%                  | 45%                 | 0 / 30            |

All three hold their certified escape ceiling on held-out data the thresholds never saw.
Capsules automating only 1% at a 5% ceiling is the system correctly refusing to overstate
what a 0.78-AUROC model can safely automate — not a bug.

A 500-unit simulated run of candle at 3% prevalence: 66% automated, 0 escapes, 170 units
deferred to review.

---

## Project layout

```
backend/vi/
  config.py          settings, paths, device
  data/visa.py        VisA parsing + calibration/test split
  features.py          frozen backbone -> patch embeddings
  models/               coreset.py, patchcore.py  (the detector)
  calibrate.py           Clopper-Pearson + threshold search  (the policy math)
  policy.py                applying a policy, projecting operational risk
  eval.py                   AUROC/AP, pixel AUROC, PRO
  drift.py                   score-drift + human/model agreement detection
  catalog.py                  cached score access
  replay.py                    simulated production-line stream
  store/                        SQLAlchemy schema
  api/                           FastAPI routes + WebSocket
backend/scripts/    download_visa, build_model, fit_policy, run_eval, make_demo_data
backend/tests/       147 tests
frontend/src/         React UI (5 screens)
```
