"""HTTP endpoints."""

from __future__ import annotations

import json

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from vi.api import service
from vi.api.schemas import (
    DriftResponse,
    EvalResponse,
    ModelSummary,
    ObjectSummary,
    PolicyCommitRequest,
    PolicyOut,
    PolicySimulateRequest,
    PolicySimulateResponse,
    ReviewOut,
    ReviewRequest,
    RunCreateRequest,
    RunOut,
    RunStats,
    UnitOut,
)
from vi.calibrate import achievable_floor
from vi.catalog import load_scores, scored_objects
from vi.config import get_settings
from vi.data.visa import ALL_OBJECTS, Split, available_objects, split_counts
from vi.drift import agreement_stats, detect_drift, prevalence_matched_reference
from vi.eval import image_metrics, score_histogram
from vi.store.db import get_session
from vi.store.models import ModelRun, Policy, Review, Run, Unit

router = APIRouter(prefix="/api")


# --------------------------------------------------------------------------- #
# Objects & models
# --------------------------------------------------------------------------- #


@router.get("/objects", response_model=list[ObjectSummary])
async def list_objects() -> list[ObjectSummary]:
    s = get_settings()
    on_disk = set(available_objects(s))
    scored = set(scored_objects(s))

    # Anything scored is listed, whether or not it is a VisA category -- a real line's
    # objects would not be, and neither is the synthetic demo fixture.
    names = [n for n in ALL_OBJECTS if n in on_disk or n in scored]
    names += sorted(scored - set(ALL_OBJECTS))

    out: list[ObjectSummary] = []
    for name in names:
        try:
            counts = split_counts(name, s)
        except ValueError:
            counts = _counts_for(name, load_scores(name))
        n_cal_defect = counts.get("cal", {}).get("anomaly", 0)
        n_cal_normal = counts.get("cal", {}).get("normal", 0)
        out.append(
            ObjectSummary(
                name=name,
                has_model=(s.banks_dir / f"{name}.pt").exists(),
                has_scores=name in scored,
                counts=counts,
                achievable_escape_floor=achievable_floor(n_cal_defect, s.delta),
                achievable_scrap_floor=achievable_floor(n_cal_normal, s.delta),
            )
        )
    return out


@router.get("/models", response_model=list[ModelSummary])
async def list_models() -> list[ModelSummary]:
    s = get_settings()
    summary_path = s.artifact_root / "build_summary.json"
    if not summary_path.exists():
        return []
    entries = json.loads(summary_path.read_text(encoding="utf-8"))
    return [
        ModelSummary(
            object_name=e["object"],
            backbone=e["model"]["backbone"],
            layers=e["model"]["layers"],
            bank_size=e["model"]["bank_size"],
            embed_dim=e["model"]["embed_dim"],
            coreset_ratio=e["model"]["coreset_ratio"],
            image_auroc=e.get("auroc"),
            average_precision=e.get("average_precision"),
        )
        for e in entries
    ]


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


@router.post("/policy/simulate", response_model=PolicySimulateResponse)
async def simulate_policy(
    req: PolicySimulateRequest, session: AsyncSession = Depends(get_session)
) -> PolicySimulateResponse:
    extra_s, extra_y = (
        await service.review_labels(session, req.object_name)
        if req.include_review_labels
        else (None, None)
    )
    try:
        _, _, payload = service.simulate(
            req.object_name,
            alpha=req.alpha_escape,
            beta=req.beta_scrap,
            delta=req.delta,
            prevalence=req.prevalence,
            extra_scores=extra_s,
            extra_labels=extra_y,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return PolicySimulateResponse(**payload)


@router.post("/policy/commit", response_model=PolicyOut)
async def commit_policy(
    req: PolicyCommitRequest, session: AsyncSession = Depends(get_session)
) -> PolicyOut:
    extra_s, extra_y = (
        await service.review_labels(session, req.object_name)
        if req.include_review_labels
        else (None, None)
    )
    try:
        fit, _, payload = service.simulate(
            req.object_name,
            alpha=req.alpha_escape,
            beta=req.beta_scrap,
            delta=req.delta,
            prevalence=req.prevalence,
            extra_scores=extra_s,
            extra_labels=extra_y,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    model = await _ensure_model_row(session, req.object_name)

    # Supersede rather than update: a policy is an audit record of a decision made with
    # the evidence available at the time.
    previous = (
        await session.execute(
            select(Policy).where(
                Policy.object_name == req.object_name, Policy.active.is_(True)
            )
        )
    ).scalars().all()

    cal = payload["calibration"]
    row = Policy(
        model_id=model.id,
        object_name=req.object_name,
        t_lo=fit.t_lo,
        t_hi=fit.t_hi,
        alpha_escape=req.alpha_escape,
        beta_scrap=req.beta_scrap,
        delta=req.delta,
        prevalence=req.prevalence,
        n_cal_defect=fit.pass_fit.n,
        n_cal_normal=fit.reject_fit.n,
        k_escape=fit.pass_fit.k,
        k_scrap=fit.reject_fit.k,
        escape_upper_bound=fit.pass_fit.risk_upper_bound,
        scrap_upper_bound=fit.reject_fit.risk_upper_bound,
        escape_floor=fit.pass_fit.floor,
        scrap_floor=fit.reject_fit.floor,
        feasible=fit.feasible,
        degenerate=fit.degenerate,
        warnings=list(fit.warnings),
        projected_automation_rate=cal["automation_rate"],
        projected_defer_rate=cal["defer_rate"],
        n_review_labels=payload["n_review_labels"],
        active=True,
    )
    session.add(row)
    await session.flush()
    for old in previous:
        old.active = False
        old.superseded_by = row.id
    await session.commit()
    await session.refresh(row)
    return PolicyOut.model_validate(row)


@router.get("/policies", response_model=list[PolicyOut])
async def list_policies(
    object_name: str | None = None,
    active_only: bool = False,
    session: AsyncSession = Depends(get_session),
) -> list[PolicyOut]:
    stmt = select(Policy).order_by(Policy.created_at.desc())
    if object_name:
        stmt = stmt.where(Policy.object_name == object_name)
    if active_only:
        stmt = stmt.where(Policy.active.is_(True))
    rows = (await session.execute(stmt)).scalars().all()
    return [PolicyOut.model_validate(r) for r in rows]


async def _ensure_model_row(session: AsyncSession, object_name: str) -> ModelRun:
    existing = (
        await session.execute(select(ModelRun).where(ModelRun.object_name == object_name))
    ).scalars().first()
    if existing:
        return existing

    s = get_settings()
    meta_path = s.banks_dir / f"{object_name}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    scoreset = load_scores(object_name)
    m = image_metrics(scoreset.scores, scoreset.labels)

    row = ModelRun(
        object_name=object_name,
        backbone=meta.get("backbone", s.backbone),
        layers=",".join(meta.get("layers", list(s.layers))),
        bank_size=meta.get("bank_size", 0),
        embed_dim=meta.get("embed_dim", 0),
        coreset_ratio=meta.get("coreset_ratio", s.coreset_ratio),
        image_auroc=m.auroc,
        average_precision=m.average_precision,
    )
    session.add(row)
    await session.flush()
    return row


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


@router.post("/runs", response_model=RunOut)
async def create_run(
    req: RunCreateRequest, session: AsyncSession = Depends(get_session)
) -> RunOut:
    from vi.replay import start_run

    policy = await session.get(Policy, req.policy_id)
    if policy is None:
        raise HTTPException(404, f"policy {req.policy_id} not found")
    if policy.object_name != req.object_name:
        raise HTTPException(
            400,
            f"policy {policy.id} was fitted for {policy.object_name!r}, not "
            f"{req.object_name!r}. Thresholds are not comparable across objects.",
        )

    run = Run(
        policy_id=policy.id,
        object_name=req.object_name,
        units_requested=req.n_units,
        rate_per_min=req.rate_per_min,
        prevalence=req.prevalence,
        seed=req.seed,
        status="running",
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    start_run(run.id)
    return RunOut.model_validate(run)


@router.get("/runs", response_model=list[RunOut])
async def list_runs(
    object_name: str | None = None, session: AsyncSession = Depends(get_session)
) -> list[RunOut]:
    stmt = select(Run).order_by(Run.started_at.desc()).limit(50)
    if object_name:
        stmt = stmt.where(Run.object_name == object_name)
    return [RunOut.model_validate(r) for r in (await session.execute(stmt)).scalars().all()]


@router.get("/runs/{run_id}", response_model=RunOut)
async def get_run(run_id: int, session: AsyncSession = Depends(get_session)) -> RunOut:
    run = await session.get(Run, run_id)
    if run is None:
        raise HTTPException(404, f"run {run_id} not found")
    return RunOut.model_validate(run)


@router.post("/runs/{run_id}/stop", response_model=RunOut)
async def stop_run(run_id: int, session: AsyncSession = Depends(get_session)) -> RunOut:
    from vi.replay import stop_run as _stop

    run = await session.get(Run, run_id)
    if run is None:
        raise HTTPException(404, f"run {run_id} not found")
    _stop(run_id)
    run.status = "stopped"
    await session.commit()
    await session.refresh(run)
    return RunOut.model_validate(run)


@router.get("/runs/{run_id}/stats", response_model=RunStats)
async def run_stats(run_id: int, session: AsyncSession = Depends(get_session)) -> RunStats:
    run = await session.get(Run, run_id)
    if run is None:
        raise HTTPException(404, f"run {run_id} not found")
    policy = await session.get(Policy, run.policy_id)

    rows = (
        await session.execute(
            select(Unit.decision, func.count()).where(Unit.run_id == run_id).group_by(Unit.decision)
        )
    ).all()
    counts = {d: n for d, n in rows}
    total = sum(counts.values())
    deferred = counts.get("defer", 0)

    reviewed = (
        await session.execute(
            select(func.count())
            .select_from(Review)
            .join(Unit, Unit.id == Review.unit_id)
            .where(Unit.run_id == run_id)
        )
    ).scalar_one()

    escapes = (
        await session.execute(
            select(func.count())
            .select_from(Unit)
            .where(Unit.run_id == run_id, Unit.decision == "auto_pass", Unit.true_label == 1)
        )
    ).scalar_one()
    n_defect = (
        await session.execute(
            select(func.count()).select_from(Unit).where(Unit.run_id == run_id, Unit.true_label == 1)
        )
    ).scalar_one()

    return RunStats(
        run_id=run_id,
        total=total,
        auto_pass=counts.get("auto_pass", 0),
        auto_reject=counts.get("auto_reject", 0),
        deferred=deferred,
        reviewed=reviewed,
        pending_review=deferred - reviewed,
        automation_rate=(total - deferred) / total if total else 0.0,
        escapes_observed=escapes,
        escape_rate_observed=escapes / n_defect if n_defect else None,
        escape_ceiling=policy.alpha_escape if policy else 0.0,
    )


# --------------------------------------------------------------------------- #
# Review queue
# --------------------------------------------------------------------------- #


@router.get("/queue", response_model=list[UnitOut])
async def review_queue(
    object_name: str | None = None,
    run_id: int | None = None,
    sort: str = Query("score_desc", pattern="^(score_desc|score_asc|arrival)$"),
    limit: int = Query(100, ge=1, le=1000),
    session: AsyncSession = Depends(get_session),
) -> list[UnitOut]:
    """Unreviewed deferred units.

    Default sort is score-descending so that if a shift ends with the queue unfinished,
    the units left unreviewed are the least suspicious ones.
    """
    stmt = (
        select(Unit)
        .outerjoin(Review, Review.unit_id == Unit.id)
        .where(Unit.decision == "defer", Review.id.is_(None))
    )
    if object_name:
        stmt = stmt.where(Unit.object_name == object_name)
    if run_id:
        stmt = stmt.where(Unit.run_id == run_id)

    order = {
        "score_desc": Unit.score.desc(),
        "score_asc": Unit.score.asc(),
        "arrival": Unit.sequence.asc(),
    }[sort]
    rows = (await session.execute(stmt.order_by(order).limit(limit))).scalars().all()
    return [_unit_out(u) for u in rows]


@router.get("/units/{unit_id}", response_model=UnitOut)
async def get_unit(unit_id: int, session: AsyncSession = Depends(get_session)) -> UnitOut:
    unit = await session.get(Unit, unit_id)
    if unit is None:
        raise HTTPException(404, f"unit {unit_id} not found")
    review = (
        await session.execute(select(Review).where(Review.unit_id == unit_id))
    ).scalars().first()
    return _unit_out(unit, review)


@router.post("/units/{unit_id}/review", response_model=ReviewOut)
async def submit_review(
    unit_id: int, req: ReviewRequest, session: AsyncSession = Depends(get_session)
) -> ReviewOut:
    unit = await session.get(Unit, unit_id)
    if unit is None:
        raise HTTPException(404, f"unit {unit_id} not found")
    existing = (
        await session.execute(select(Review).where(Review.unit_id == unit_id))
    ).scalars().first()
    if existing is not None:
        raise HTTPException(409, f"unit {unit_id} has already been reviewed")

    review = Review(
        unit_id=unit_id,
        verdict=req.verdict,
        reviewer=req.reviewer,
        blinded=req.blinded,
        duration_ms=req.duration_ms,
        notes=req.notes,
    )
    session.add(review)
    await session.commit()
    await session.refresh(review)
    return ReviewOut.model_validate(review)


@router.delete("/units/{unit_id}/review", status_code=204)
async def undo_review(unit_id: int, session: AsyncSession = Depends(get_session)) -> None:
    """Undo support for the keyboard-driven queue -- a misfired keystroke must be
    recoverable, or reviewers slow down to avoid one."""
    review = (
        await session.execute(select(Review).where(Review.unit_id == unit_id))
    ).scalars().first()
    if review is None:
        raise HTTPException(404, f"no review on unit {unit_id}")
    await session.delete(review)
    await session.commit()


def _unit_out(unit: Unit, review: Review | None = None) -> UnitOut:
    return UnitOut(
        id=unit.id,
        run_id=unit.run_id,
        sequence=unit.sequence,
        uid=unit.uid,
        object_name=unit.object_name,
        score=unit.score,
        decision=unit.decision,
        true_label=unit.true_label,
        image_url=f"/api/units/{unit.id}/image",
        heatmap_url=f"/api/units/{unit.id}/heatmap" if unit.heatmap_rel else None,
        reviewed=review is not None,
        review_verdict=review.verdict if review else None,
        created_at=unit.created_at,
    )


# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #


@router.get("/units/{unit_id}/image")
async def unit_image(unit_id: int, session: AsyncSession = Depends(get_session)):
    unit = await session.get(Unit, unit_id)
    if unit is None:
        raise HTTPException(404, f"unit {unit_id} not found")
    s = get_settings()
    path = (s.data_root / unit.image_rel).resolve()
    # The path comes from our own DB, but resolve-and-check anyway: this endpoint would
    # otherwise be a file-read primitive if a bad row ever landed in units.
    if not path.is_file() or not path.is_relative_to(s.data_root.resolve()):
        raise HTTPException(404, "image not available")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/units/{unit_id}/heatmap")
async def unit_heatmap(unit_id: int, session: AsyncSession = Depends(get_session)):
    unit = await session.get(Unit, unit_id)
    if unit is None or not unit.heatmap_rel:
        raise HTTPException(404, "heatmap not available")
    s = get_settings()
    path = (s.heatmaps_dir / unit.heatmap_rel).resolve()
    if not path.is_file() or not path.is_relative_to(s.heatmaps_dir.resolve()):
        raise HTTPException(404, "heatmap not available")
    return FileResponse(path, media_type="image/png")


# --------------------------------------------------------------------------- #
# Eval & drift
# --------------------------------------------------------------------------- #


@router.get("/eval/{object_name}", response_model=EvalResponse)
async def evaluate(object_name: str) -> EvalResponse:
    try:
        scoreset = load_scores(object_name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    m = image_metrics(scoreset.scores, scoreset.labels)
    return EvalResponse(
        object_name=object_name,
        image_auroc=m.auroc,
        average_precision=m.average_precision,
        n_normal=m.n_normal,
        n_defect=m.n_defect,
        score_histogram=score_histogram(scoreset.scores, scoreset.labels),
        counts=_counts_for(object_name, scoreset),
    )


def _counts_for(object_name: str, scoreset) -> dict[str, dict[str, int]]:
    """Split counts, preferring the dataset metadata but falling back to the scores.

    The metadata includes the train split, which is never scored and so cannot be
    recovered from the .npz. But an object scored outside VisA (a real line, a test
    fixture) has no metadata at all, and the endpoint should still report what it has
    rather than 500.
    """
    try:
        return split_counts(object_name, get_settings())
    except ValueError:
        counts: dict[str, dict[str, int]] = {}
        for split, label in zip(scoreset.splits, scoreset.labels, strict=True):
            bucket = counts.setdefault(str(split), {"normal": 0, "anomaly": 0})
            bucket["anomaly" if label == 1 else "normal"] += 1
        return counts


@router.get("/drift/{object_name}", response_model=DriftResponse)
async def drift(
    object_name: str,
    run_id: int | None = None,
    session: AsyncSession = Depends(get_session),
) -> DriftResponse:
    """Live scores against the calibration distribution, plus human-model agreement."""
    try:
        scoreset = load_scores(object_name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    # The reference must be mixed to the same defect rate as the live stream, or this
    # measures class balance rather than drift. Prefer the run's stated prevalence; fall
    # back to the active policy's, then the configured default.
    prevalence = get_settings().prevalence
    if run_id:
        run = await session.get(Run, run_id)
        if run is not None:
            prevalence = run.prevalence
    else:
        active = (
            await session.execute(
                select(Policy).where(
                    Policy.object_name == object_name, Policy.active.is_(True)
                )
            )
        ).scalars().first()
        if active is not None:
            prevalence = active.prevalence

    cal = scoreset.subset(Split.CAL)
    reference = prevalence_matched_reference(cal.scores, cal.labels, prevalence)

    stmt = select(Unit.score).where(Unit.object_name == object_name)
    if run_id:
        stmt = stmt.where(Unit.run_id == run_id)
    live = np.array((await session.execute(stmt)).scalars().all(), dtype=float)

    result = detect_drift(reference, live)

    agree_stmt = (
        select(Unit.score, Review.verdict)
        .join(Review, Review.unit_id == Unit.id)
        .where(Unit.object_name == object_name)
    )
    if run_id:
        agree_stmt = agree_stmt.where(Unit.run_id == run_id)
    pairs = (await session.execute(agree_stmt)).all()
    agreement = (
        agreement_stats(
            np.array([]),
            np.array([p[1] for p in pairs], dtype=int),
            np.array([p[0] for p in pairs], dtype=float),
        )
        if pairs
        else {"n": 0}
    )

    return DriftResponse(object_name=object_name, **result.as_dict(), agreement=agreement)
