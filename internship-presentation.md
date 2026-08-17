# Internship Presentation — Visual Inspection with Selective Automation

## How to use this document

Written for a **10-minute presentation + Q&A**, the most common internship review format.
Timing marks assume ~130 words/minute. Adaptations at the end for 5-minute and 20-minute
slots.

Spoken content is in blockquotes. Everything else is a delivery note or slide cue — do
not read those aloud.

**What this audience is evaluating.** Unlike a conference talk, an internship panel is
assessing you at least as much as the artifact. In practice they are checking four
things: can you scope a problem, can you justify your decisions, are you honest about
what you don't know, and can you explain technical work to someone who wasn't in it with
you. This script is built to demonstrate those, in that order of weight.

---

## Slide map

| # | Slide | Time |
|---|---|---|
| 1 | Title | 0:00 |
| 2 | The problem | 0:20 |
| 3 | Prior work vs. my contribution | 1:10 |
| 4 | System architecture (3 layers) | 1:50 |
| 5 | Design decision 1 — model normal, not defects | 3:00 |
| 6 | Design decision 2 — certified vs. observed risk | 3:40 |
| 7 | Design decision 3 — prevalence-invariant metrics | 4:40 |
| 8 | Live demo (or recorded fallback) | 5:15 |
| 9 | Results | 7:00 |
| 10 | Engineering practice | 8:15 |
| 11 | Limitations & next steps | 9:00 |
| 12 | Summary / questions | 9:35 |

---

## 0:00–0:20 — Slide 1: Title

*Stand still, don't start clicking. Give the room a beat to settle.*

> Good [morning/afternoon]. I'm going to walk you through a system I built for automated
> visual quality inspection on a production line.
>
> In one sentence: it decides which manufactured units can be cleared automatically and
> which need a human inspector — and it can state a statistically defensible bound on how
> often that automated decision is wrong.

---

## 0:20–1:10 — Slide 2: The problem

*Slide: a photo of a production line or a VisA sample image. One line of text. Don't put
the script on the slide.*

> The setup is straightforward. A camera photographs every unit coming off a line, and
> something has to decide whether that unit ships.
>
> The obvious framing is "train a model to detect defects." That framing is largely
> solved, and it's not what I want to focus on. The harder question — the one that
> determines whether this is deployable — is: **how much of that decision can you safely
> hand to the machine, and how do you demonstrate that it's safe?**
>
> Those are different problems. A model can be ninety-five percent accurate and still be
> completely unsuitable as an automated quality gate, because "ninety-five percent
> accurate" doesn't tell a plant manager how many defective units per shift are going to
> reach a customer. That number is what they actually need, and producing it defensibly
> is what I spent most of this project on.

---

## 1:10–1:50 — Slide 3: Prior work vs. my contribution

*Put this early. Volunteering the boundary between what you used and what you built,
before anyone asks, is read as an integrity signal. Burying it looks evasive.*

*Slide: two columns, short bullets.*

> Before I go further, I want to be explicit about what's mine and what isn't.
>
> **Not mine:** the dataset is VisA, Amazon Science's public anomaly-detection benchmark —
> about eleven thousand real product photographs across twelve categories, with
> pixel-level defect masks. The scoring method is PatchCore, a published technique from
> CVPR 2022. The backbone is a pretrained ImageNet model. Clopper-Pearson intervals are
> textbook statistics.
>
> **Mine:** I implemented PatchCore from the paper rather than importing an existing
> library, because the layer above it needs access to internals a library wouldn't expose.
> And the layer above it — the decision policy, which is the substance of this project —
> is my design: the threshold-fitting procedure, the drift monitoring, and the full
> operating application around them.
>
> So: known detector, carefully implemented. Novel decision layer on top.

---

## 1:50–3:00 — Slide 4: Architecture

*Slide: three boxes, left to right — Score → Decide → Operate. Arrows. Minimal text.*

> The system has three layers.
>
> **Scoring.** A frozen pretrained backbone converts each image into local patch features.
> I build a memory bank of patch features drawn from thousands of known-good units, then
> compress it to about one percent of its size using coreset selection, so lookup stays
> fast. A new unit's anomaly score is the distance from its most unusual patch to the
> nearest normal patch ever recorded. It also produces a heatmap showing *where* the
> anomaly is, which matters later for the human reviewers.
>
> **Deciding.** Two thresholds over that score. Below the lower one, auto-pass. Above the
> upper one, auto-reject. Between them, defer to a human. How those two thresholds get
> chosen is the core of the project and I'll cover it on the next slides.
>
> **Operating.** A web application — FastAPI backend, React frontend, five screens — so
> this is something a supervisor could actually run a shift against, rather than a
> notebook that produces a number.

---

## 3:00–3:40 — Slide 5: Decision 1 — model normal, not defects

*Slide: heading + one supporting visual (normal manifold sketch, or a defect example).*

> Three design decisions I want to justify. First: the detector is trained only on
> non-defective units. It never sees a labelled defect during training.
>
> That's deliberate. In manufacturing, defects are rare and their failure modes are
> open-ended — you cannot collect a labelled example of every way a part can fail. A
> supervised classifier only recognises failure modes present in its training set, which
> means the failure mode you didn't anticipate is exactly the one it misses.
>
> Modelling what *normal* looks like inverts that. Anything sufficiently far from the
> normal manifold gets flagged, whether or not anyone has catalogued it before. The
> tradeoff is that you give up some accuracy on defect types you *do* have labels for. For
> a safety-relevant quality gate, I judged that trade worth making.

---

## 3:40–4:40 — Slide 6: Decision 2 — certified vs. observed risk

*This is the intellectual centre of the presentation. Slow down. If you are running long,
cut elsewhere — never here.*

*Slide: "0 escapes out of 70 → true rate could still be 4.2%". Big, simple.*

> Second, and this is the central idea.
>
> Suppose you set a threshold, evaluate it, and observe zero defects slipping through out
> of seventy you checked. The observed escape rate is zero percent. But if the true rate
> were three percent, observing zero escapes in seventy trials is still entirely
> plausible. Small samples don't earn tight guarantees.
>
> The rate you *observed* and the rate you can *certify* are different quantities.
> Conflating them is a well-known way for quality systems to fail quietly in production.
>
> So I inverted the procedure. Rather than choosing a threshold and measuring the
> outcome, the system fits the threshold *to a target guarantee*. You specify: "I need the
> escape rate provably below five percent, at ninety-five percent confidence." It computes
> a Clopper-Pearson upper confidence bound at each candidate threshold, walking from most
> conservative outward, and selects the last threshold that still satisfies the ceiling.
> That yields the maximum automation the evidence supports at that confidence level.
>
> The same procedure runs independently for the auto-reject threshold, protecting good
> units from being scrapped.
>
> And the behaviour I consider most important is what happens when your target is not
> achievable. With seventy labelled defects, there is a hard floor on how tight a bound
> *any* method can certify. If you request tighter, the system reports "not certifiable,"
> shows you the floor, and declines to fit. That refusal is a designed feature. A system
> that always returns a comfortable number is one you cannot trust on the occasion it
> matters.

---

## 4:40–5:15 — Slide 7: Decision 3 — prevalence-invariant metrics

*Slide: the two formulas, plainly.*

> Third, briefly, because it affects whether any of this transfers to a real line.
>
> I measure risk class-conditionally: escape rate is "probability of auto-pass *given the
> unit is actually defective*," not a blended accuracy figure.
>
> The reason is that the benchmark data is roughly fifty percent defective, while a real
> production line might be one to five percent. Any metric that mixes the classes —
> accuracy, F1 — changes value with that mix, so a number calibrated on the benchmark
> would not mean the same thing in a factory. Class-conditional rates are invariant to
> prevalence, so they transfer. Prevalence is reintroduced explicitly afterwards, to
> convert into the operational figures a manager wants, like expected escapes per ten
> thousand units shipped.

---

## 5:15–7:00 — Slide 8: Demo

*Have a recorded video or screenshots on the next slide as fallback. If the live app
misbehaves, switch within five seconds — do not debug in front of the panel. Say simply:
"I'll use the recording," and continue. Recovering smoothly reads better than a demo that
works.*

*Narrate continuously while navigating. Don't click in silence.*

**Policy Studio**
> This is the policy configuration screen. As I adjust the risk ceiling, the resulting
> automation rate updates. This marker is the achievable floor I described — and the
> control cannot be moved past it. It's enforced, not advisory.

**Line Monitor**
> Here's a simulated production run: units streaming in over a websocket, each being
> auto-passed, auto-rejected, or deferred according to the committed policy. Automation
> rate is displayed here, and immediately beside it, observed escapes against the certified
> ceiling. I deliberately never display automation rate in isolation, because it is a
> figure you can always improve by accepting more risk.

**Review Queue**
> Deferred units arrive here. This screen is designed around a person doing this for a
> full shift: keyboard-driven, sorted most-suspicious-first, so an interrupted shift
> leaves the least risky units unreviewed.
>
> One detail worth noting — there's a blind mode that hides the model's score and heatmap.
> If a reviewer sees the model's opinion while forming their own, their verdict is
> partially an echo of the model rather than independent evidence. Only blind reviews are
> permitted to feed back into the calibration set. Otherwise the system could gradually
> validate itself against its own outputs.

---

## 7:00–8:15 — Slide 9: Results

*Slide: the results table. Let the numbers be visible while you talk — don't read the
table aloud cell by cell.*

> Results across three categories.
>
> On the easier ones — candles and printed circuit boards — detection AUROC is point
> nine-five to point nine-nine, and the policy layer automates between thirty-four and
> sixty-seven percent of units at a five percent escape ceiling.
>
> I want to spend the remaining time on the third one, because I think it's the more
> informative result. On capsules, the hardest category in the benchmark, my detector
> reaches only point seven-eight AUROC. At a five percent ceiling, the policy layer
> automates one percent of units.
>
> That is the correct output, not a failure. A system reporting a comfortable automation
> rate on a detector that weak would be misrepresenting the risk to whoever depends on it.
> This one performs the calculation and concludes the model isn't yet good enough to
> automate this category safely.
>
> There's a second detail there worth mentioning: on capsules, pixel-level localisation
> scores point nine-two, well above the point seven-eight image-level score. The heatmap
> finds the defects; the whole-image aggregation can't rank them cleanly. That's a
> concrete signal about where to invest next.
>
> Finally, validation. For every configuration, I verified the guarantee on a held-out
> split the thresholds were never fitted against: zero escapes out of thirty held-out
> defects, in every case. The bound held on data it couldn't have been tuned to.

---

## 8:15–9:00 — Slide 10: Engineering practice

*Slide: "147 tests" plus two of the bugs. This section differentiates you; most candidate
presentations skip it entirely.*

> Briefly on how I validated the work, because for a system whose entire value is
> trustworthiness, testing isn't a formality.
>
> There are a hundred and forty-seven tests. The statistical core is verified against an
> independent implementation — scipy's binomial distribution — rather than against itself,
> plus an end-to-end test that the certified guarantee holds out of sample.
>
> Two bugs worth mentioning, because both failed *silently*, which is the dangerous kind.
> The ground-truth defect masks in VisA are encoded as zero-and-one rather than the more
> common zero-to-255. My threshold assumed the latter, which silently zeroed every mask —
> and because a metric computed on an empty mask returns "not a number" rather than
> raising an error, the entire localisation evaluation reported nothing at all, with no
> error anywhere. Separately, my drift detector initially raised an alarm on every healthy
> run, because it was comparing a low-defect-rate live stream against a fifty-percent
> benchmark distribution and detecting that difference rather than actual drift. An alarm
> that always fires is worse than no alarm, because operators learn to ignore it.
>
> Both are now regression-tested.

---

## 9:00–9:35 — Slide 11: Limitations and next steps

*Volunteer these. Being asked for limitations you haven't considered is much worse than
naming them yourself.*

> Three honest limitations.
>
> **First**, the calibration sets are small — around seventy labelled examples per class,
> which is what the benchmark provides. That directly bounds how tight a guarantee is
> achievable. The natural next step is active learning: prioritising which uncertain units
> get human review, so the confidence bound tightens as quickly as possible per unit of
> human effort.
>
> **Second**, drift detection currently flags distribution shift but doesn't act on it. A
> human has to decide to recalibrate. Closing that loop safely needs care — automatic
> recalibration is a way to silently drift your own safety guarantees.
>
> **Third**, this is validated on a public benchmark, not a real production line. Real
> lines bring lighting variation, fixture changes, and camera drift that VisA doesn't
> capture.

---

## 9:35–10:00 — Slide 12: Summary

> To summarise: the detector here is an established published technique, implemented
> carefully. The contribution is the decision layer above it — turning an anomaly score
> into an automation decision with a bound you can defend, and refusing to overstate that
> bound when the evidence doesn't support it.
>
> The broader takeaway I'd offer is that the hard part of automating a judgment was never
> making the prediction. It's establishing how much of the decision you can responsibly
> delegate. Thank you — I'm happy to take questions.

---
---

# Q&A preparation

Do not script answers; rehearse them as talking points so they sound like thinking rather
than recitation. Two to three sentences each is the right length. If you don't know
something, say so and say what you'd do to find out — that is scored well, and bluffing
is scored very badly.

### Technical depth

**Why PatchCore rather than a fine-tuned CNN, an autoencoder, or a newer method?**
No defect labels required, generalises to unseen defect types, strong published results on
this benchmark, and it produces localisation for free. An autoencoder would also work
unsupervised but tends to reconstruct defects too well. I implemented it directly rather
than using a library because the policy layer needs raw patch distances.

**Why Clopper-Pearson and not a normal approximation or bootstrap?**
Clopper-Pearson is exact and conservative, which is the right bias for a safety bound. The
normal approximation is unreliable precisely in the regime I operate in — small n, and
observed counts at or near zero. Bootstrap would also struggle at zero observed failures.

**Doesn't scanning many thresholds inflate your error rate — isn't that multiple testing?**
It would be for an unordered grid search. I use fixed-sequence testing: because risk is
monotone in the threshold and the sequence is walked in a single pre-specified order,
stopping at first failure, family-wise error is controlled without a correction. A
Bonferroni adjustment here would be conservative for no benefit.

**How do you know your statistics implementation is correct?**
Cross-checked against scipy's binomial CDF, plus property tests — monotonicity,
boundary behaviour at zero and n failures — and a synthetic test that plants a known true
rate and confirms the bound behaves as expected.

### Judgment and scope

**What was the hardest part?**
Not the detector — that was the well-specified part. The difficulty was designing the
decision layer so the interface can't overstate the guarantee: enforcing the achievable
floor in the UI, keeping metrics prevalence-invariant, and restricting calibration
feedback to blind reviews. Each of those is a way the system could have quietly lied.

**What would you do differently starting over?**
I'd build the evaluation harness before the model. Two of my worst bugs — the mask
encoding and the drift false alarms — were silent failures that produced plausible-looking
output. Stronger verification earlier would have caught both sooner.

**How did you decide when it was "done"?**
I set the completion criterion up front: the certified guarantee had to hold on a held-out
split the thresholds never saw. That's the one check that validates everything above it —
if the bound doesn't hold out of sample, nothing built on it is trustworthy.

**Does this generalise beyond visual inspection?**
Yes. The policy layer is domain-agnostic — it needs a score and a label, nothing about
images. The same construction applies to fraud scoring, clinical triage, or content
moderation: anywhere you're deciding what to automate versus escalate under a risk budget.

### Process

**Did you build this alone? What did you use?**
Answer plainly and specifically: name the libraries, the published method you implemented,
and any tooling you used. Panels respond well to precise attribution and poorly to vagueness.

**How long did it take, and how did you plan it?**
Describe the actual sequence: dataset and split logic first, then the detector, then the
policy layer, then the application, with the out-of-sample guarantee check as the gate.
Mentioning that you built the synthetic-data fixture so you could develop the UI while the
dataset downloaded is a good concrete example of unblocking yourself.

---

# Delivery notes

**Pacing.** Read the script aloud once with a timer and adjust — natural pace varies
±15% between speakers. If you finish at 8:30, that's fine; don't pad.

**Where to cut if you're running long.** In order: the engineering-practice section (10),
then the third design decision (7), then compress results (9) to the capsules example
alone. Never cut slide 6 — certified vs. observed risk is the reason this project is
interesting.

**Demo insurance.** Record a two-minute screen capture in advance and keep it one slide
away. Rehearse the switch. A panel remembers how you handled the failure, not that it
happened.

**Language to avoid.** "Obviously," "simply," "just" — they read as dismissive of the
listener. "Basically" before a technical claim signals you're about to be imprecise. Avoid
"I think it's pretty good" — give the number instead.

**Don't undersell.** Saying "it's only a prototype" or "it's nothing special" invites the
panel to agree. State scope factually instead: validated on a public benchmark, not
deployed on a physical line.

**Don't oversell either.** Don't call it production-ready — it has no authentication, no
deployment story, and no real-line validation, and a panel will find that in ninety
seconds of questioning. Naming the gap first is strictly better.

---

# Format adaptations

**5-minute version.** Slides 1, 2, 4, 6, 8 (60-second demo), 9, 12. Drop prior-work detail
to a single sentence in the opener; drop design decisions 1 and 3, engineering practice,
and limitations — hold those for Q&A.

**20-minute version.** Keep everything, and expand three places: add a slide walking the
threshold-fitting procedure concretely on real numbers; extend the demo to include the
Model & Eval and Audit & Drift screens; expand engineering practice into a fuller
discussion of the silent-failure bugs and what they changed about your testing approach.

**If asked to present without slides.** Lead with slide 6's content — certified versus
observed risk — as the opening rather than the midpoint. Without visuals you need the
strongest idea first, and the architecture overview matters less when nobody can see a
diagram.
