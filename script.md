# Presentation Script — Visual Inspection with Selective Automation

**Total slot: 20 minutes — 9' presentation (scripted below) + 6' interview (prep notes,
not scripted) + 5' buffer.**

Target pace: ~130 words/minute spoken. Each section has a running time-check so you can
tell mid-talk whether you're on pace. If you're behind at the 6' mark, cut from **Section
5 (results)** first — it's the most compressible — never from Section 3, that's the whole
point of the talk.

---

## 0:00–0:45 — Open with the problem, not the solution

> A production line has a camera. It photographs every unit that comes off the line, and
> somebody has to decide: does this one ship, or not?
>
> The easy version of this problem is "build a model that spots defects." That part is
> solved — it's a known recipe. The hard version, the one that actually matters if you're
> going to put this in a factory, is: **how much of that decision can you hand to the
> machine, and how do you prove — not assume, prove — that doing so is safe?**
>
> That's what I built. Not a defect detector. A decision system that knows the limits of
> its own confidence.

*(Pause half a second. Let "knows the limits of its own confidence" land — that's the
thesis of the whole talk.)*

---

## 0:45–2:15 — What it does, in one pass

> Three pieces.
>
> **First, scoring.** Every image gets an anomaly score — a single number saying how far
> this unit is from what "normal" looks like. I used PatchCore: a frozen, pretrained
> image backbone extracts local patch features, and I build a memory bank of patch
> features from thousands of known-good units. A new unit's score is just: how far is its
> weirdest patch from anything in that bank of normals? No training on defects required —
> which matters, because defects are rare and their failure modes are open-ended. You
> can't collect a labelled example of every way a part can break. But you *can* collect
> thousands of good ones, and anything sufficiently unlike them gets flagged, seen before
> or not.
>
> **Second — and this is the actual contribution — deciding.** A score alone is just a
> number. I turn it into a decision using two thresholds: below the first, auto-pass.
> Above the second, auto-reject. In between, send it to a person. And the thresholds
> aren't picked by eyeballing a chart — they're the output of a statistical search that I
> hand-derived and implemented, which I'll walk through in a minute, because it's the
> part I actually want you to remember from this talk.
>
> **Third, operating it.** A full web app — five screens — so this isn't a notebook, it's
> something a line supervisor could actually run a shift on: a live monitor, a review
> queue for the humans, a policy-tuning screen, an evaluation screen, and a drift-audit
> screen that catches the system going stale.
>
> I built and validated this against VisA — Amazon's public benchmark, real product
> photos, twelve object categories, pixel-level defect masks. Ten thousand, eight hundred
> images.

**[Check: ~2:15]**

---

## 2:15–5:00 — The core idea: certified risk, not a vibe

*(This is the longest section on purpose. Everything else in the project is in service of
this idea. Slow down here.)*

> Here's the part that's actually hard, and it's not the neural network.
>
> Say you set a threshold and you test it: zero defects slipped through, out of seventy
> that you checked. Great — zero percent escape rate. Except... is it? You checked
> seventy. If the true escape rate were, say, three percent, seeing zero escapes in
> seventy tries is still completely plausible. Small samples don't earn tight guarantees.
> The *observed* rate and the rate you can actually *certify* are different numbers, and
> conflating them is how quality systems fail in the field, quietly, for months, before
> anyone notices.
>
> So instead of picking a threshold and checking what happens, I flipped it: I fit the
> threshold *to a target statistical guarantee.* You tell the system: "I want the
> auto-pass threshold such that the escape rate is provably under five percent, with
> ninety-five percent confidence." I compute a Clopper-Pearson upper confidence bound —
> the standard exact method for bounding a binomial rate — at every candidate threshold,
> walking from the most conservative outward, and I take the *last* one that still
> satisfies the ceiling. That's the maximum automation the data can support at that
> confidence level. Not a guess. A proof.
>
> And this cuts both ways — there's a second threshold, the auto-reject one, protecting
> good units from being wrongly scrapped, with exactly the same guarantee.
>
> The part I'm proudest of is what the system does when it *can't* hit your target. If
> you only have seventy labelled defects, there is a mathematical floor — call it the
> achievable floor — on how tight a guarantee any method can certify from that much data.
> Ask for something tighter, and the system doesn't quietly fudge it. It tells you: not
> certifiable, here's the floor, here's how many more labels you'd need. That refusal is
> the feature. A system that always gives you a comfortable-sounding number is a system
> you can't trust the one time it matters.
>
> One more design choice worth thirty seconds: I score risk *class-conditionally* — the
> escape rate is "probability of auto-pass, given the unit is actually defective," not
> some blended accuracy number. VisA's test data is about fifty percent defective. A real
> factory line might be one percent. Any metric that blends the classes changes value
> depending on that mix and doesn't transfer from a benchmark to a real line. These two
> rates don't drift with prevalence — so they're what I calibrate against. Prevalence
> only re-enters afterward, explicitly, to convert into numbers a plant manager actually
> wants — like escapes per ten thousand units shipped.

**[Check: ~5:00 — you should have about 4 minutes left]**

---

## 5:00–7:00 — Show it live

*(Switch to the app here. Narrate over the demo — don't stop talking while clicking.)*

> Let me show you rather than tell you.

**[Policy Studio]**
> This is Policy Studio. I drag the risk ceiling — watch the automation rate respond in
> real time, and watch this — *(point at the floor line)* — the slider physically cannot
> go past what this object's calibration data can certify. That wall is the achievable
> floor I just described. It's not a warning label, it's a hard constraint.

**[Line Monitor]**
> Here's a simulated production run — units streaming in live over a websocket, each one
> getting auto-passed, auto-rejected, or deferred against the policy I just committed.
> Automation rate up top, but right beside it — always beside it, never alone — observed
> escapes against the ceiling. Because automation rate by itself is a number you can
> always inflate by just taking more risk. I refuse to show it without its cost.

**[Review Queue]**
> And this is where the deferred units land — the ones the model wasn't confident enough
> to decide alone. Built for a human doing this all shift: keyboard-only, J to pass, F
> for defect, U to undo. Sorted worst-first, so if a shift gets interrupted, what's left
> unreviewed is the least risky stuff. And — this matters — there's a blind mode. If a
> reviewer sees the model's own heatmap while deciding, their verdict is partly an echo
> of the model, not independent evidence. Only blind reviews are allowed to feed back
> into calibration and tighten that floor over time. Otherwise the system could quietly
> validate itself.

**[Check: ~7:00]**

---

## 7:00–8:30 — Results, and the result I actually trust

> On the hardest VisA category in my test set — capsules — my detector gets point
> seven-eight AUROC. Mediocre, honestly. And at a five percent escape ceiling, the policy
> layer automates... one percent of units.
>
> I want to be really clear that this is the correct answer, not a failure. A system that
> reported a comfortable eighty percent automation rate on a model that weak would be
> lying to whoever's relying on it. This one does the math and says: this model isn't
> good enough to automate here yet, send it to a human. That refusal, running
> automatically, off real statistics, is the entire point of the project.
>
> On the easier categories — candle, PCB — it automates sixty-six, sixty-seven percent of
> units, and on every single one of these, I validated the guarantee on data the
> threshold never saw during fitting: zero escapes observed, out of thirty held-out
> defects, every time. The number I promised held up on the number I couldn't cheat.

**[Check: ~8:30]**

---

## 8:30–9:00 — Close

> The anomaly detector here is a known, published technique — PatchCore — that I
> implemented myself from the paper, because I needed full control over what it outputs
> to feed the layer above it. That layer above it — the risk-constrained threshold
> search, the drift detection, the whole operating system around it — is what I designed
> and built for this project, backed by a hundred and forty-seven tests, including a
> cross-check of my statistics against an independent implementation.
>
> The thesis, one more time: the hard part of automation was never spotting the defect.
> It's knowing, and proving, how much you can trust the machine to decide alone. Happy to
> take questions.

**[Hard stop: 9:00]**

---
---

# Interview prep (6') — not scripted, just primed answers

Don't script this — it kills the rhythm of Q&A. But have these cold, in one or two
sentences each, so you're not thinking on your feet for the obvious ones.

**"Why PatchCore and not [fine-tuned CNN / anomalib / your own architecture]?"**
No defect labels needed, generalizes to unseen defect types, well-published and
reproducible. I implemented it myself rather than importing `anomalib` specifically
because the policy layer needs to reach into raw patch distances — I needed the internals,
not a black box.

**"What happens when the achievable floor is looser than what the business needs?"**
Two honest paths: collect more labelled data (the floor tightens as `n` grows — it's
`1 − δ^(1/n)`), or accept a looser ceiling and route more to humans. The system will
never silently fabricate a tighter guarantee than the data supports — that's the whole
design.

**"How do you know the Clopper-Pearson interval is implemented correctly?"**
It's tested against `scipy.stats.beta` independently, plus a synthetic recovery test
where I plant a known true escape rate and confirm the bound behaves as the binomial math
predicts.

**"Isn't fixed-sequence testing at risk of p-hacking across thresholds?"**
No — that's exactly what fixed-sequence testing avoids. Because the risk is monotone in
the threshold and I walk the sequence in one fixed, pre-specified order (most
conservative to least), stopping at first failure, there's no multiple-comparisons
penalty needed. A naive grid search *would* need a Bonferroni correction; this doesn't.

**"What's the biggest weakness / what would you do with more time?"**
Two things: (1) the calibration sets are small (~70 per class) because that's what VisA
gives you — real deployments would want an active-learning loop prioritizing which
uncertain units get reviewed first to shrink the floor fastest. (2) drift detection flags
distribution shift statistically, but doesn't yet auto-trigger recalibration — right now
a human has to act on the alert.

**"Does this generalize beyond visual inspection?"**
Yes — the policy layer doesn't know anything about images. It only needs a score and a
label. Same math applies to fraud scoring, medical triage, content moderation — anywhere
you're deciding what to automate vs. escalate under a risk budget.

**"How long did this take / what was hardest?"**
Frame honestly: the detector was the fast part. The threshold math and making sure the
UI never overstates the guarantee (the achievable-floor wall, the class-conditional
metrics, blind-mode-only calibration feedback) is where the actual design time went.

---

# Buffer (5')

No content planned — this is slack for: questions running long, a demo hiccup, or the
room wanting to go deeper on the stats. If it goes unused, don't fill it. Ending early is
fine.
