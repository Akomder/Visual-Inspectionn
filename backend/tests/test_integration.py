"""End-to-end: commit a policy, replay a line, review the queue, recalibrate.

Runs on synthetic scores so it exercises the whole path without the dataset. The check
that matters most is that decisions observed on the live stream are *identical* to applying
the policy offline — the monitor, the database, and the eval screen must never be able to
disagree about what happened to a unit.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient


@pytest.fixture(scope="module")
def artifact_root(tmp_path_factory):
    """A scored object with a deliberate overlap, so the deferral band is non-empty."""
    root = tmp_path_factory.mktemp("e2e")
    rng = np.random.default_rng(99)

    n_cal_n, n_cal_d, n_test_n, n_test_d = 120, 70, 60, 40
    normals = rng.normal(0.0, 1.0, n_cal_n + n_test_n)
    defects = rng.normal(2.5, 1.0, n_cal_d + n_test_d)

    scores = np.concatenate([normals, defects])
    labels = np.concatenate([np.zeros(normals.size, int), np.ones(defects.size, int)])
    splits = np.concatenate([
        np.array(["cal"] * n_cal_n + ["test"] * n_test_n),
        np.array(["cal"] * n_cal_d + ["test"] * n_test_d),
    ])
    uids = np.array([f"widget/x/{i:04d}" for i in range(scores.size)])
    images = np.array([f"widget/Data/Images/Normal/{i:04d}.JPG" for i in range(scores.size)])

    (root / "scores").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        root / "scores" / "widget.npz",
        scores=scores,
        labels=labels,
        uids=uids,
        images=images,
        splits=splits,
    )
    return root


@pytest_asyncio.fixture
async def client(artifact_root, monkeypatch):
    from vi.catalog import clear_cache
    from vi.config import get_settings
    from vi.store import db

    monkeypatch.setenv("VI_ARTIFACT_ROOT", str(artifact_root))
    monkeypatch.setenv("VI_DATA_ROOT", str(artifact_root / "data"))
    get_settings.cache_clear()
    clear_cache()
    get_settings().ensure_dirs()

    await db.dispose()
    get_settings().db_path.unlink(missing_ok=True)

    from vi.api.app import app

    await db.init_db()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        yield c

    from vi.replay import shutdown

    await shutdown()
    await db.dispose()
    get_settings.cache_clear()
    clear_cache()


POLICY = {
    "object_name": "widget",
    "alpha_escape": 0.15,
    "beta_scrap": 0.10,
    "delta": 0.05,
    "prevalence": 0.05,
}


@pytest.mark.asyncio
async def test_full_loop_commit_replay_review_recalibrate(client) -> None:
    from vi.catalog import clear_cache
    from vi.replay import channel

    # --- 1. commit a policy -------------------------------------------------
    policy = (await client.post("/api/policy/commit", json=POLICY)).json()
    assert policy["feasible"], policy["warnings"]
    assert policy["t_lo"] < policy["t_hi"], "expected a non-empty deferral band"

    # --- 2. replay a run, capturing the live stream -------------------------
    n_units = 60
    res = await client.post(
        "/api/runs",
        json={
            "object_name": "widget",
            "policy_id": policy["id"],
            "n_units": n_units,
            "rate_per_min": 600,  # 10/s: fast, but slow enough to subscribe mid-run
            "prevalence": 0.30,  # high, so defects reach the queue quickly
            "seed": 5,
        },
    )
    assert res.status_code == 200, res.text
    run = res.json()

    queue = channel(run["id"]).subscribe(maxsize=512)

    events: list[dict] = []
    deadline = asyncio.get_running_loop().time() + 40
    while asyncio.get_running_loop().time() < deadline:
        try:
            event = await asyncio.wait_for(queue.get(), timeout=10.0)
        except TimeoutError:
            break
        if event["type"] == "unit":
            events.append(event)
        elif event["type"] in {"run_finished", "run_stopped", "run_failed"}:
            break

    assert events, "no units streamed"

    # --- 3. the live decisions must match offline scoring exactly -----------
    from vi.policy import Policy

    offline = Policy(
        t_lo=policy["t_lo"],
        t_hi=policy["t_hi"],
        alpha_escape=policy["alpha_escape"],
        beta_scrap=policy["beta_scrap"],
        delta=policy["delta"],
    )
    for event in events:
        assert event["decision"] == offline.decide(event["score"]).value, (
            f"unit {event['uid']} streamed as {event['decision']} but scores to "
            f"{offline.decide(event['score']).value} offline"
        )

    # --- 4. persisted rows must agree with the stream -----------------------
    # The subscription is established just after the run starts, so the first unit or two
    # can be missed. The database is authoritative; the stream is asserted to be a
    # consistent subset of it rather than exhaustive.
    stats = (await client.get(f"/api/runs/{run['id']}/stats")).json()
    assert stats["total"] == n_units
    assert stats["deferred"] + stats["auto_pass"] + stats["auto_reject"] == stats["total"]
    assert len(events) <= stats["total"]
    assert sum(1 for e in events if e["decision"] == "defer") <= stats["deferred"]

    # --- 5. work the review queue -------------------------------------------
    pending = (await client.get("/api/queue?object_name=widget&sort=score_desc")).json()
    assert pending, "deferred units did not reach the queue"

    scores = [u["score"] for u in pending]
    assert scores == sorted(scores, reverse=True), "queue not sorted most-suspicious-first"
    for unit in pending:
        assert policy["t_lo"] <= unit["score"] <= policy["t_hi"]

    reviewed = pending[:5]
    for unit in reviewed:
        res = await client.post(
            f"/api/units/{unit['id']}/review",
            json={"verdict": unit["true_label"], "blinded": True, "duration_ms": 1200},
        )
        assert res.status_code == 200

    # double-review is a conflict, not a silent overwrite
    dup = await client.post(
        f"/api/units/{reviewed[0]['id']}/review", json={"verdict": 0, "blinded": True}
    )
    assert dup.status_code == 409

    after = (await client.get("/api/queue?object_name=widget")).json()
    assert len(after) == len(pending) - len(reviewed)

    # undo returns a unit to the queue
    assert (await client.delete(f"/api/units/{reviewed[0]['id']}/review")).status_code == 204
    assert len((await client.get("/api/queue?object_name=widget")).json()) == len(after) + 1

    # --- 6. blinded reviews feed back into calibration ----------------------
    clear_cache()
    sim = (await client.post("/api/policy/simulate", json=POLICY)).json()
    assert sim["n_review_labels"] == len(reviewed) - 1  # one was undone
    assert sim["calibration"]["n_defect"] + sim["calibration"]["n_normal"] > 190

    # --- 7. recommitting supersedes and records the extra labels ------------
    updated = (await client.post("/api/policy/commit", json=POLICY)).json()
    assert updated["id"] != policy["id"]
    assert updated["n_review_labels"] == len(reviewed) - 1

    active = (await client.get("/api/policies?object_name=widget&active_only=true")).json()
    assert [p["id"] for p in active] == [updated["id"]]


@pytest.mark.asyncio
async def test_unblinded_reviews_do_not_enter_calibration(client) -> None:
    """An unblinded verdict was made with the model's opinion in view, so it is partly an
    echo of the model. Counting it as independent evidence would let the model tighten a
    bound it has not earned."""
    from vi.catalog import clear_cache
    from vi.replay import channel

    policy = (await client.post("/api/policy/commit", json=POLICY)).json()
    res = await client.post(
        "/api/runs",
        json={
            "object_name": "widget",
            "policy_id": policy["id"],
            "n_units": 40,
            "rate_per_min": 600,
            "prevalence": 0.30,
            "seed": 3,
        },
    )
    assert res.status_code == 200, res.text
    run = res.json()

    queue = channel(run["id"]).subscribe(maxsize=256)
    deadline = asyncio.get_running_loop().time() + 40
    while asyncio.get_running_loop().time() < deadline:
        try:
            event = await asyncio.wait_for(queue.get(), timeout=10.0)
        except TimeoutError:
            break
        if event["type"] != "unit":
            break

    pending = (await client.get("/api/queue?object_name=widget")).json()
    assert pending
    for unit in pending[:3]:
        await client.post(
            f"/api/units/{unit['id']}/review", json={"verdict": 1, "blinded": False}
        )

    clear_cache()
    sim = (await client.post("/api/policy/simulate", json=POLICY)).json()
    assert sim["n_review_labels"] == 0


@pytest.mark.asyncio
async def test_stopping_a_run_marks_it_stopped(client) -> None:
    policy = (await client.post("/api/policy/commit", json=POLICY)).json()
    run = (
        await client.post(
            "/api/runs",
            json={
                "object_name": "widget",
                "policy_id": policy["id"],
                "n_units": 5000,
                "rate_per_min": 120,  # slow enough that it is still running
                "prevalence": 0.05,
            },
        )
    ).json()

    await asyncio.sleep(0.2)
    stopped = (await client.post(f"/api/runs/{run['id']}/stop")).json()
    assert stopped["status"] == "stopped"
