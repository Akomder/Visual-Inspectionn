"""Line simulator.

Replays held-out test images at a configurable rate, applying the committed policy and
broadcasting a decision per unit.

Two choices worth stating:

**Only the held-out test split is replayed.** Calibration images are what set the
thresholds; streaming them back would be marking your own homework, and the observed
escape rate would flatter the policy.

**Prevalence is resampled.** VisA's test split is roughly 50% defective. A line is 1-5%.
Replaying the benchmark balance would produce a monitor screen that looks nothing like a
factory and a deferral rate that overstates the reviewer workload by an order of magnitude.
So units are drawn with replacement at the operator's stated prevalence.

Scores come from the cache rather than the model: the images were scored once at build
time, and re-running a GPU forward pass per unit would cap the replay rate for no gain.
The decisions are identical either way, which is asserted in the tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field

import numpy as np

from vi.catalog import load_scores
from vi.config import get_settings
from vi.data.visa import Split
from vi.policy import Decision, Policy
from vi.store.db import session_scope
from vi.store.models import Policy as PolicyRow
from vi.store.models import Run, Unit, utcnow

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Broadcast
# --------------------------------------------------------------------------- #


@dataclass
class RunChannel:
    """Fan-out to every websocket watching one run.

    Queues are bounded and drop-oldest on overflow. A slow or stalled browser tab must
    not be able to stall the replay driver or grow memory without limit -- the monitor is a
    live view, and a client that has fallen behind is better served by recent events than
    by a backlog.
    """

    subscribers: set[asyncio.Queue] = field(default_factory=set)

    def subscribe(self, maxsize: int = 256) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.subscribers.discard(q)

    def publish(self, event: dict) -> None:
        for q in list(self.subscribers):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(event)


_channels: dict[int, RunChannel] = {}
_tasks: dict[int, asyncio.Task] = {}


def channel(run_id: int) -> RunChannel:
    return _channels.setdefault(run_id, RunChannel())


def start_run(run_id: int) -> asyncio.Task:
    if run_id in _tasks and not _tasks[run_id].done():
        return _tasks[run_id]
    task = asyncio.create_task(_drive(run_id), name=f"replay-{run_id}")
    _tasks[run_id] = task
    return task


def stop_run(run_id: int) -> None:
    task = _tasks.get(run_id)
    if task and not task.done():
        task.cancel()


async def shutdown() -> None:
    for task in list(_tasks.values()):
        task.cancel()
    for task in list(_tasks.values()):
        with contextlib.suppress(asyncio.CancelledError):
            await task
    _tasks.clear()
    _channels.clear()


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def sample_stream(
    object_name: str, n_units: int, prevalence: float, seed: int
) -> list[tuple[int, float, int]]:
    """Draw a stream of (index, score, label) at the requested prevalence.

    Sampling is with replacement -- the held-out split has only ~30 defects per object, far
    fewer than a run needs. Repetition is honest here: it is a replay, not new data, and
    nothing downstream treats the units as independent evidence.
    """
    scoreset = load_scores(object_name).subset(Split.TEST)
    labels = scoreset.labels
    defect_idx = np.flatnonzero(labels == 1)
    normal_idx = np.flatnonzero(labels == 0)
    if defect_idx.size == 0 or normal_idx.size == 0:
        raise ValueError(f"{object_name}: held-out split lacks one of the classes")

    rng = np.random.default_rng(seed)
    is_defect = rng.random(n_units) < prevalence
    picks = np.where(
        is_defect,
        rng.choice(defect_idx, n_units),
        rng.choice(normal_idx, n_units),
    )
    return [(int(i), float(scoreset.scores[i]), int(labels[i])) for i in picks]


async def _drive(run_id: int) -> None:
    s = get_settings()
    ch = channel(run_id)

    async with session_scope() as session:
        run = await session.get(Run, run_id)
        if run is None:
            log.warning("replay: run %s vanished", run_id)
            return
        policy_row = await session.get(PolicyRow, run.policy_id)
        if policy_row is None:
            log.warning("replay: policy %s vanished", run.policy_id)
            return
        policy = Policy(
            t_lo=policy_row.t_lo,
            t_hi=policy_row.t_hi,
            alpha_escape=policy_row.alpha_escape,
            beta_scrap=policy_row.beta_scrap,
            delta=policy_row.delta,
            object_name=policy_row.object_name,
        )
        object_name = run.object_name
        n_units = run.units_requested
        interval = 60.0 / run.rate_per_min
        prevalence = run.prevalence
        seed = run.seed

    scoreset = load_scores(object_name).subset(Split.TEST)
    stream = sample_stream(object_name, n_units, prevalence, seed)

    counts = {d.value: 0 for d in Decision}
    escapes = 0
    try:
        for seq, (idx, score, label) in enumerate(stream):
            decision = policy.decide(score)
            counts[decision.value] += 1
            if decision is Decision.AUTO_PASS and label == 1:
                escapes += 1

            uid = str(scoreset.uids[idx])
            heatmap_rel = f"{uid.replace('/', '__')}.png"
            if not (s.heatmaps_dir / heatmap_rel).exists():
                heatmap_rel = None

            async with session_scope() as session:
                unit = Unit(
                    run_id=run_id,
                    sequence=seq,
                    uid=uid,
                    object_name=object_name,
                    image_rel=str(scoreset.images[idx]),
                    heatmap_rel=heatmap_rel,
                    score=score,
                    decision=decision.value,
                    true_label=label,
                )
                session.add(unit)
                await session.commit()
                await session.refresh(unit)
                unit_id = unit.id

            ch.publish(
                {
                    "type": "unit",
                    "run_id": run_id,
                    "unit_id": unit_id,
                    "sequence": seq,
                    "uid": uid,
                    "score": score,
                    "decision": decision.value,
                    "true_label": label,
                    "image_url": f"/api/units/{unit_id}/image",
                    "heatmap_url": f"/api/units/{unit_id}/heatmap" if heatmap_rel else None,
                    "totals": dict(counts),
                    "escapes_observed": escapes,
                }
            )
            await asyncio.sleep(interval)

        await _finish(run_id, "completed")
        ch.publish({"type": "run_finished", "run_id": run_id, "totals": dict(counts)})

    except asyncio.CancelledError:
        await _finish(run_id, "stopped")
        ch.publish({"type": "run_stopped", "run_id": run_id, "totals": dict(counts)})
        raise
    except Exception:
        log.exception("replay: run %s failed", run_id)
        await _finish(run_id, "failed")
        ch.publish({"type": "run_failed", "run_id": run_id})


async def _finish(run_id: int, status: str) -> None:
    async with session_scope() as session:
        run = await session.get(Run, run_id)
        if run is not None:
            run.status = status
            run.finished_at = utcnow()
            await session.commit()
