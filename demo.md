# Demo Guide — Visual Inspection with Selective Automation

A step-by-step walkthrough: how to run the system and what to do once it's running.

Serves two purposes — a self-guided "get this working" guide, and a runbook for
demonstrating it live. If you're presenting, read **§7 Live demo runbook** last; it's the
condensed version to keep open on a second screen.

**Commands are shown for Windows.** On macOS/Linux, replace `.venv/Scripts/python` with
`.venv/bin/python` throughout.

---

## 1. What you're going to end up with

Two servers and a browser tab:

| Component | Address | What it is |
|---|---|---|
| Backend | `http://127.0.0.1:8000` | FastAPI — scoring, policy fitting, replay stream |
| API docs | `http://127.0.0.1:8000/docs` | Auto-generated, useful for showing the API surface |
| Frontend | `http://localhost:5173` | React UI, five screens |

And a working loop: fit a decision policy → run a simulated production line → clear the
deferred units by hand → watch the calibration tighten.

---

## 2. One-time setup

### 2.1 Create the environment

```bash
python -m venv .venv
```

### 2.2 Install PyTorch

GPU (CUDA 12.6):
```bash
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

CPU only — works fine, just slower to build memory banks:
```bash
.venv/Scripts/python -m pip install torch torchvision
```

> **Install PyTorch first, before the next step.** The project pins a torch version range
> specifically so that installing the rest of the dependencies can't silently replace a
> CUDA build with a CPU one from PyPI. Installing in the other order can still leave you
> on CPU.

### 2.3 Install the project

```bash
.venv/Scripts/python -m pip install -e "backend[dev]"
```

### 2.4 Verify

```bash
.venv/Scripts/python -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

Expected — either is fine:
```
torch 2.9.1+cu126 | CUDA: True
```

### 2.5 Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

---

## 3. Get data — pick one path

### Path A — Synthetic demo data (~2 minutes, no download, no GPU needed)

Best for a first run, a laptop without a GPU, or rehearsing the demo on a plane.

```bash
.venv/Scripts/python backend/scripts/make_demo_data.py
```

This generates a synthetic product ("a brushed-metal plate with four rivets"), introduces
realistic defects at varying severity, and then runs **the real pipeline** over it —
memory bank, coreset, scoring, heatmaps. Nothing about the ML is faked; only the images
are synthetic.

Expected tail of output:
```
  image AUROC 0.9963   AP 0.9972
  normal  mean score 23.746
  defect  mean score 45.537

  scores -> C:\data\visual-inspection\artifacts\scores\demo.npz
```

You now have an object named `demo` available in the UI. **Skip to §4.**

### Path B — Real VisA data (~30–60 min, mostly download)

The real benchmark. Use this for actual results.

```bash
.venv/Scripts/python backend/scripts/download_visa.py --dest C:/data/visual-inspection
```

~1.9 GB. The script stages to a `.part` file and verifies the archive before promoting it:

```
verifying archive…
  12,122 members across 13 objects
verified and promoted to VisA_20220922.tar
Extracting VisA_20220922.tar -> C:\data\visual-inspection\VisA
```

> That verification isn't ceremony. Two consecutive zero-blocks are a valid tar
> end-of-archive marker, so a truncated download opens without error and silently extracts
> one object out of twelve. This bit me for real during development — hence the check.

Then build the models. Three objects, roughly 3–8 minutes on a GPU:

```bash
.venv/Scripts/python backend/scripts/build_model.py --objects candle,capsules,pcb1
```

Expected:
```
  candle       AUROC=0.9851  AP=0.9871
  capsules     AUROC=0.7775  AP=0.8735
  pcb1         AUROC=0.9545  AP=0.9242
```

Add `--objects` names to build more; all twelve are available. Nothing needs re-running
after this — scores are cached to disk, which is what makes threshold re-fitting
interactive later.

---

## 4. Start the servers

Two terminals.

**Terminal 1 — backend:**
```bash
.venv/Scripts/python -m uvicorn vi.api.app:app --reload --app-dir backend
```

Wait for:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

**Terminal 2 — frontend:**
```bash
cd frontend
npm run dev
```

Wait for:
```
  ➜  Local:   http://localhost:5173/
```

**Check both are healthy:**
```bash
curl http://127.0.0.1:8000/api/health
```
```json
{"status":"ok","version":"0.1.0","device":"cuda","data_root":"...","artifact_root":"..."}
```

Open `http://localhost:5173`.

---

## 5. The command-line demonstration (optional, but strong for technical audiences)

Before touching the UI, this one command shows the statistical core with no interface in
the way:

```bash
.venv/Scripts/python backend/scripts/fit_policy.py --objects candle --alpha 0.05 --beta 0.08
```

```
=== candle ===
t_lo (auto-pass) : t=25.9904  0/70 violations  empirical=0.0000  UCB(95%)=0.0419  ceiling=0.0500  floor=0.0419  OK
t_hi (auto-reject): t=29.2683  1/70 violations  empirical=0.0143  UCB(95%)=0.0660  ceiling=0.0800  floor=0.0419  OK
  band: auto-pass < 25.99 | defer | auto-reject > 29.27

  calibration (fitted here, so optimistic by construction):
    escape rate  P(pass|defect)  = 0.0000  (UCB 0.0419)
    ...
  held-out test (never seen by the fit -- this is the real check):
    escape rate  P(pass|defect)  = 0.0000  (UCB 0.0950)
    guarantee: escape 0.0000 vs ceiling 0.0500  -> HOLDS
```

**What to point at, in order:**

1. `0/70 violations` and `empirical=0.0000` — zero escapes observed.
2. `UCB(95%)=0.0419` — but the *certified* bound is 4.19%, not 0%. Seventy samples cannot
   prove better than that.
3. `floor=0.0419` — and that is the achievable floor. No method could certify tighter from
   this much data.
4. `guarantee: ... -> HOLDS` — and the bound held on data the thresholds never saw.

Try asking for something impossible:

```bash
.venv/Scripts/python backend/scripts/fit_policy.py --objects candle --alpha 0.005 --beta 0.08
```

```
! alpha=0.005 is below the achievable floor 0.0419 for n=70 calibration defects.
  No auto-pass threshold can be certified; collect more labelled defects or relax alpha.
```

It refuses rather than fabricating a threshold. That refusal is the design.

---

## 6. The UI walkthrough

### Step 0 — Pick an object

Top-right dropdown. Choose `candle` (strong result) or `demo` if you took Path A.

### Step 1 — Policy Studio → fit and commit a policy

Navigate to **Policy Studio**.

**Left rail — the controls:**
- **Escape ceiling** — how many real defects the automation may ship. Start at 5%.
- **False-scrap ceiling** — how many good units it may wrongly reject. Set 8%.
- **Confidence (δ)** — bounds hold with probability 1−δ. Leave at 5%.
- **Assumed prevalence** — real-world defect rate. Leave at 3%.

**Try this first:** drag the escape ceiling slider all the way left.

→ It stops at ~4.19% and won't go further. The note underneath reads *"at the limit of
what this data can certify."* That wall is the achievable floor, enforced in the UI.

**Right side — what updates live:**
- **Automation / Escapes per 10k / Good scrapped per 10k / Reviewers** — the operational
  consequences, recomputed as you drag.
- **Risk–coverage chart** — automation rate on x, escape rate on y. The blue line is
  observed; the shaded amber band is the upper confidence bound. *The gap between them is
  headroom the sample size doesn't actually support.*
- **Calibration vs. Held-out test** — same policy, two datasets, each with a
  `holds` / `violated` badge. The held-out card is the honest one.
- **Threshold evidence** — the raw counts behind each threshold.

Click **Commit policy**. A confirmation appears noting the previous policy was
*superseded, not overwritten*.

### Step 2 — Line Monitor → run a simulated production line

Navigate to **Line Monitor**.

Set: **Units** 500, **Units/min** 600, **Prevalence** 3%.

Click **Start run**.

Watch:
- **Automation rate** climbs and settles (~66% for candle).
- **Escapes observed** sits beside it, against the certified ceiling — deliberately never
  shown alone, since automation rate is trivially improvable by taking more risk.
- **Arriving units** strip fills left-to-right, newest first. Colour bar = decision. A red
  pip in the corner = genuinely defective ground truth.

> To make the run last through a longer demo, drop Units/min to ~60.

### Step 3 — Review Queue → clear deferred units by hand

Navigate to **Review Queue**. The deferred units are waiting here.

**Point out, in this order:**

1. **The image and heatmap.** Toggle `Overlay` / `Side` / `Blink`. Blink alternates the
   two — small localised differences the eye slides past in a static overlay pop out under
   alternation.
2. **The score band** (right rail). Shows *where inside the deferral zone* this unit sits.
   "91% into band" means it nearly got auto-rejected. That's context the image alone can't
   give.
3. **Keyboard workflow.** `J` = pass, `F` = defect, `U` = undo, `←`/`→` = browse. Press a
   few. Never touch the mouse — that's the point, someone does this all shift.
4. **Sort order.** Defaults to most-suspicious-first, so an interrupted shift leaves the
   *least* risky units unreviewed.
5. **Blind mode** (`B`). Score and heatmap disappear. Explain: a verdict formed while
   looking at the model's opinion is partly an echo of it, so only blind reviews are
   allowed back into calibration.

Review 3–5 units **with blind mode on**.

### Step 4 — Close the loop

Go back to **Policy Studio**. Under *"Include blinded review labels"* the count has
increased. Those verdicts are now part of the calibration set — the achievable floor
tightens as the line runs.

### Step 5 — Model & Eval

Navigate to **Model & Eval**.

- **AUROC / AP** at the top.
- **Score distributions** — normal (green) vs. defective (red), sharing one binning, with
  the deferral band shaded over them. *Where the two overlap is exactly where the band
  sits.* The reason for human review is visible, not asserted.
- **Data splits** — train / calibration / test, with the note that calibration defect
  count caps the tightest certifiable escape rate.

### Step 6 — Audit & Drift

Navigate to **Audit & Drift**.

- **PSI / KS** against the calibration distribution.
- **Live units** shows both total and *distinct* count — during replay these differ,
  because replay samples with replacement from a small held-out pool. The effective
  sample size is the distinct count, and the screen says so rather than false-alarming.
- **Policy history** — every policy ever committed, with the evidence behind it. Superseded
  ones remain. "Why was this unit auto-passed six months ago" has an answer.

---

## 7. Live demo runbook (condensed)

Keep this open on a second screen. Assumes servers already running and models already
built.

| # | Do | Say / point at |
|---|---|---|
| 1 | Object picker → `candle` | — |
| 2 | Policy Studio, drag escape slider fully left | "It stops. That's the achievable floor — enforced, not advisory." |
| 3 | Set 5% / 8%, click Commit | "Superseded, not overwritten. It's an audit record." |
| 4 | Line Monitor → Start run (500 @ 600/min) | "Automation rate — and beside it, always, escapes against ceiling." |
| 5 | Review Queue → Blink toggle | "Alternation makes small defects pop." |
| 6 | Point at score band | "91% into the band — nearly auto-rejected." |
| 7 | Press `B`, then `J`/`F` a few times | "Blind mode. Only these count as independent evidence." |
| 8 | Back to Policy Studio, show label count | "The floor tightens as the line runs." |
| 9 | Model & Eval → histogram | "The overlap *is* the deferral band." |

**If short on time**, cut to steps 2, 4, 5, 7. Those carry the argument.

---

## 8. Reset to a clean state

Between rehearsals, clear policies/runs/reviews without rebuilding models:

```bash
# Stop the backend first (Ctrl+C), then:
del C:\data\visual-inspection\artifacts\inspection.db
```

Restart the backend — the schema is recreated empty. Memory banks and cached scores are
untouched, so this takes seconds rather than minutes.

Also clear the browser's saved selection (the app remembers your object and run in
`localStorage`): open DevTools → Application → Local Storage → delete the `vi.*` keys, or
just hard-refresh with `Ctrl+Shift+R`.

**Full rebuild** (only if you changed the model code):
```bash
.venv/Scripts/python backend/scripts/build_model.py --objects candle,capsules,pcb1 --force
```

---

## 9. Troubleshooting

**`CUDA: False` when you expected True**
Something reinstalled a CPU build. Reinstall torch from the CUDA index (§2.2), then
re-verify. Installing `backend[dev]` *before* torch is the usual cause.

**Out of memory during `build_model.py`**
Lower the scoring chunk size:
```bash
set VI_SCORE_CHUNK=2048
```
On a 6 GB card the default peaks around 5.9 GB — close to the edge. Also try
`VI_BATCH_SIZE=4`.

**Frontend loads but every panel says "no scored objects"**
The backend can't find cached scores. Confirm `artifacts/scores/*.npz` exists, and that
`VI_ARTIFACT_ROOT` points where `build_model.py` wrote. `curl http://127.0.0.1:8000/api/health`
echoes the paths it's actually using.

**"No active policy for X"**
Expected before you've committed one. Go to Policy Studio and commit.

**Review Queue is empty**
Nothing has been deferred yet. Either the run hasn't produced deferred units, or the
policy's band is empty (`DEGENERATE`). Start a run, or tighten the escape ceiling so the
band reopens.

**Vite shows a stale CSS or build error after editing styles**
Tailwind config changes need a dev-server restart, and occasionally a cache clear:
```bash
rmdir /s /q frontend\node_modules\.vite
```

**Port already in use**
Something's still running from a previous session:
```bash
netstat -ano | findstr :8000
taskkill /PID <pid> /F
```

---

## 10. Verify everything works

```bash
.venv/Scripts/python -m pytest backend/tests -q
```

```
147 passed
```

Worth running once before any demo — it's the fastest confirmation that nothing in the
environment has drifted.
