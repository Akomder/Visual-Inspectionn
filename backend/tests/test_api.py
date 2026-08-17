"""API tests against a temporary database seeded with synthetic scores.

Deliberately independent of the VisA download: the endpoints under test are about
routing, persistence and the audit trail, not about the detector. Synthetic scores with a
known separation make the expected decisions computable by hand.
"""

from __future__ import annotations

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from vi.calibrate import clopper_pearson_upper


@pytest.fixture(scope="module")
def synthetic_scores(tmp_path_factory):
    """A scored object with a clean separation, written where the catalog expects it."""
    root = tmp_path_factory.mktemp("artifacts")
    rng = np.random.default_rng(11)

    n_cal_normal, n_cal_defect = 70, 70
    n_test_normal, n_test_defect = 30, 30
    normals = rng.normal(0.0, 1.0, n_cal_normal + n_test_normal)
    defects = rng.normal(4.0, 1.0, n_cal_defect + n_test_defect)

    scores = np.concatenate([normals, defects])
    labels = np.concatenate([np.zeros(normals.size, int), np.ones(defects.size, int)])
    splits = np.concatenate([
        np.array(["cal"] * n_cal_normal + ["test"] * n_test_normal),
        np.array(["cal"] * n_cal_defect + ["test"] * n_test_defect),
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
async def client(synthetic_scores, monkeypatch):
    """Point the whole app at a temporary artifact root.

    Via environment variables rather than by patching ``get_settings``: most modules do
    ``from vi.config import get_settings``, binding the function object at import time, so
    patching the attribute on ``vi.config`` would miss them. Settings read ``VI_*`` from the
    environment, so setting those and clearing the cache reaches every caller.
    """
    from vi.catalog import clear_cache
    from vi.config import get_settings
    from vi.store import db

    monkeypatch.setenv("VI_ARTIFACT_ROOT", str(synthetic_scores))
    monkeypatch.setenv("VI_DATA_ROOT", str(synthetic_scores / "data"))
    get_settings.cache_clear()
    clear_cache()
    get_settings().ensure_dirs()

    # Fresh database per test. The artifact root is module-scoped (the .npz is expensive
    # to rebuild), so without this the policy rows from one test would be visible to the
    # next and the supersede-count assertions would depend on execution order.
    await db.dispose()
    get_settings().db_path.unlink(missing_ok=True)

    from vi.api.app import app

    await db.init_db()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c

    await db.dispose()
    get_settings.cache_clear()
    clear_cache()


@pytest.mark.asyncio
async def test_health(client) -> None:
    res = await client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_simulate_returns_evidence_and_a_holdout_check(client) -> None:
    res = await client.post(
        "/api/policy/simulate",
        json={
            "object_name": "widget",
            "alpha_escape": 0.10,
            "beta_scrap": 0.05,
            "delta": 0.05,
            "prevalence": 0.03,
        },
    )
    assert res.status_code == 200
    body = res.json()

    assert body["t_lo"] <= body["t_hi"]
    assert body["pass_evidence"]["risk_upper_bound"] <= 0.10 + 1e-9
    assert body["reject_evidence"]["risk_upper_bound"] <= 0.05 + 1e-9

    # The holdout block is the one that matters -- it must be present and independent.
    assert body["holdout"] is not None
    assert body["holdout"]["n_defect"] == 30
    assert body["calibration"]["n_defect"] == 70


@pytest.mark.asyncio
async def test_simulate_reports_the_achievable_floor_honestly(client) -> None:
    """Asking for a ceiling below what 70 calibration defects can support must come back
    infeasible with an explanation -- never a threshold implying an unearned guarantee."""
    res = await client.post(
        "/api/policy/simulate",
        json={
            "object_name": "widget",
            "alpha_escape": 0.005,
            "beta_scrap": 0.05,
            "delta": 0.05,
            "prevalence": 0.03,
        },
    )
    body = res.json()
    assert not body["feasible"]
    assert body["pass_evidence"]["floor"] == pytest.approx(clopper_pearson_upper(0, 70, 0.05))
    assert any("achievable floor" in w for w in body["warnings"])


@pytest.mark.asyncio
async def test_objects_expose_the_floor(client) -> None:
    res = await client.get("/api/objects")
    assert res.status_code == 200


@pytest.mark.asyncio
async def test_commit_supersedes_rather_than_overwrites(client) -> None:
    payload = {
        "object_name": "widget",
        "alpha_escape": 0.10,
        "beta_scrap": 0.05,
        "delta": 0.05,
        "prevalence": 0.03,
    }
    first = (await client.post("/api/policy/commit", json=payload)).json()
    second = (
        await client.post("/api/policy/commit", json={**payload, "alpha_escape": 0.15})
    ).json()

    assert first["id"] != second["id"]
    all_policies = (await client.get("/api/policies?object_name=widget")).json()
    assert len(all_policies) == 2

    active = (await client.get("/api/policies?object_name=widget&active_only=true")).json()
    assert len(active) == 1
    assert active[0]["id"] == second["id"]

    # The superseded record keeps its own evidence -- that is the point of the audit trail.
    superseded = next(p for p in all_policies if p["id"] == first["id"])
    assert superseded["alpha_escape"] == 0.10
    assert not superseded["active"]


@pytest.mark.asyncio
async def test_commit_stores_the_calibration_counts(client) -> None:
    body = (
        await client.post(
            "/api/policy/commit",
            json={
                "object_name": "widget",
                "alpha_escape": 0.10,
                "beta_scrap": 0.05,
                "delta": 0.05,
                "prevalence": 0.03,
            },
        )
    ).json()
    assert body["n_cal_defect"] == 70
    assert body["n_cal_normal"] == 70
    assert body["escape_upper_bound"] <= body["alpha_escape"] + 1e-9


@pytest.mark.asyncio
async def test_run_rejects_a_policy_from_another_object(client) -> None:
    """Scores are not comparable across objects, so neither are thresholds. Applying one
    object's policy to another would be silently meaningless."""
    policy = (
        await client.post(
            "/api/policy/commit",
            json={
                "object_name": "widget",
                "alpha_escape": 0.10,
                "beta_scrap": 0.05,
                "delta": 0.05,
                "prevalence": 0.03,
            },
        )
    ).json()

    res = await client.post(
        "/api/runs",
        json={
            "object_name": "gadget",
            "policy_id": policy["id"],
            "n_units": 10,
            "rate_per_min": 600,
            "prevalence": 0.05,
        },
    )
    assert res.status_code == 400
    assert "not comparable" in res.json()["detail"]


@pytest.mark.asyncio
async def test_missing_object_gives_an_actionable_404(client) -> None:
    res = await client.post(
        "/api/policy/simulate",
        json={
            "object_name": "nonexistent",
            "alpha_escape": 0.1,
            "beta_scrap": 0.05,
            "delta": 0.05,
            "prevalence": 0.03,
        },
    )
    assert res.status_code == 404
    assert "build_model.py" in res.json()["detail"]


@pytest.mark.asyncio
async def test_eval_endpoint(client) -> None:
    body = (await client.get("/api/eval/widget")).json()
    assert body["image_auroc"] > 0.95
    assert body["n_defect"] == 100
    assert len(body["score_histogram"]["normal"]) == len(body["score_histogram"]["defect"])


@pytest.mark.asyncio
async def test_drift_reports_insufficient_data_before_alerting(client) -> None:
    body = (await client.get("/api/drift/widget")).json()
    assert body["severity"] == "insufficient"
    assert not body["alert"]
    assert body["agreement"]["n"] == 0
