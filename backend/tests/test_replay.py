"""Tests for the line simulator and policy application on streams."""

from __future__ import annotations

import numpy as np
import pytest

from vi.policy import Decision, Policy


@pytest.fixture
def policy() -> Policy:
    return Policy(t_lo=1.0, t_hi=3.0, alpha_escape=0.05, beta_scrap=0.02, delta=0.05)


def test_decide_many_matches_decide_elementwise(policy: Policy) -> None:
    """The replay driver uses the scalar path and the analysis code uses the vector path.
    If they ever disagree, the monitor and the eval screen would show different histories
    of the same run."""
    rng = np.random.default_rng(0)
    scores = rng.uniform(-1, 5, size=2000)
    vector = policy.decide_many(scores)
    for s, v in zip(scores, vector, strict=True):
        assert policy.decide(float(s)) is v


def test_decisions_partition_the_stream(policy: Policy) -> None:
    rng = np.random.default_rng(1)
    scores = rng.uniform(-1, 5, size=1000)
    decisions = policy.decide_many(scores)
    counts = {d: int((decisions == d).sum()) for d in Decision}
    assert sum(counts.values()) == scores.size
    assert all(c > 0 for c in counts.values())


def test_sample_stream_hits_the_requested_prevalence(monkeypatch) -> None:
    """Prevalence resampling is what makes the replay resemble a line rather than a
    50/50 benchmark. If it drifts, the deferral rate and reviewer projection are wrong."""
    from vi import replay
    from vi.catalog import ScoreSet

    n = 400
    fake = ScoreSet(
        object_name="candle",
        scores=np.concatenate([np.zeros(n), np.ones(n)]),
        labels=np.concatenate([np.zeros(n, int), np.ones(n, int)]),
        uids=np.array([f"u{i}" for i in range(2 * n)]),
        images=np.array([f"img{i}.JPG" for i in range(2 * n)]),
        splits=np.array(["test"] * (2 * n)),
    )
    monkeypatch.setattr(replay, "load_scores", lambda _name: fake)

    for target in (0.01, 0.05, 0.2):
        stream = replay.sample_stream("candle", 20_000, target, seed=7)
        observed = np.mean([label for _, _, label in stream])
        assert observed == pytest.approx(target, abs=0.01)


def test_sample_stream_is_reproducible_for_a_seed(monkeypatch) -> None:
    """A run records its seed; replaying it must give the identical unit sequence, or the
    audit trail cannot be reconstructed."""
    from vi import replay
    from vi.catalog import ScoreSet

    fake = ScoreSet(
        object_name="candle",
        scores=np.arange(200, dtype=float),
        labels=np.array([i % 2 for i in range(200)]),
        uids=np.array([f"u{i}" for i in range(200)]),
        images=np.array([f"img{i}.JPG" for i in range(200)]),
        splits=np.array(["test"] * 200),
    )
    monkeypatch.setattr(replay, "load_scores", lambda _name: fake)

    a = replay.sample_stream("candle", 500, 0.05, seed=42)
    b = replay.sample_stream("candle", 500, 0.05, seed=42)
    c = replay.sample_stream("candle", 500, 0.05, seed=43)
    assert a == b
    assert a != c


def test_sample_stream_rejects_a_single_class_split(monkeypatch) -> None:
    from vi import replay
    from vi.catalog import ScoreSet

    fake = ScoreSet(
        object_name="candle",
        scores=np.zeros(10),
        labels=np.zeros(10, dtype=int),
        uids=np.array([f"u{i}" for i in range(10)]),
        images=np.array([f"img{i}.JPG" for i in range(10)]),
        splits=np.array(["test"] * 10),
    )
    monkeypatch.setattr(replay, "load_scores", lambda _name: fake)
    with pytest.raises(ValueError, match="lacks one of the classes"):
        replay.sample_stream("candle", 100, 0.05, seed=0)


@pytest.mark.asyncio
async def test_channel_drops_oldest_when_a_subscriber_stalls() -> None:
    """A browser tab that stops reading must not stall the driver or grow memory."""
    from vi.replay import RunChannel

    ch = RunChannel()
    q = ch.subscribe(maxsize=4)
    for i in range(20):
        ch.publish({"type": "unit", "sequence": i})

    assert q.qsize() == 4
    drained = [q.get_nowait()["sequence"] for _ in range(4)]
    assert drained == [16, 17, 18, 19]  # newest retained, oldest dropped


@pytest.mark.asyncio
async def test_unsubscribe_stops_delivery() -> None:
    from vi.replay import RunChannel

    ch = RunChannel()
    q = ch.subscribe()
    ch.unsubscribe(q)
    ch.publish({"type": "unit"})
    assert q.empty()
