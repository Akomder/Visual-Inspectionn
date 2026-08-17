"""Database schema.

Design note: a ``Policy`` row is an **audit record**, not a settings blob. It stores not
just the thresholds but the ceilings, confidence level and calibration counts that produced
them. Months later, "why was this unit auto-passed?" must be answerable, and the answer is
only meaningful alongside the evidence available at the time. Policies are therefore never
updated in place -- a change writes a new row and supersedes the old one.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class ModelRun(Base):
    """A built PatchCore memory bank for one object."""

    __tablename__ = "models"

    id: Mapped[int] = mapped_column(primary_key=True)
    object_name: Mapped[str] = mapped_column(String(64), index=True)
    backbone: Mapped[str] = mapped_column(String(64))
    layers: Mapped[str] = mapped_column(String(64))
    bank_size: Mapped[int] = mapped_column(Integer)
    embed_dim: Mapped[int] = mapped_column(Integer)
    coreset_ratio: Mapped[float] = mapped_column(Float)
    image_auroc: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    pixel_auroc: Mapped[float | None] = mapped_column(Float, nullable=True)
    pixel_pro: Mapped[float | None] = mapped_column(Float, nullable=True)
    ms_per_image: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    policies: Mapped[list[Policy]] = relationship(back_populates="model")


class Policy(Base):
    """A committed decision rule plus the full evidence behind it. Immutable."""

    __tablename__ = "policies"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"), index=True)
    object_name: Mapped[str] = mapped_column(String(64), index=True)

    t_lo: Mapped[float] = mapped_column(Float)
    t_hi: Mapped[float] = mapped_column(Float)

    # the request
    alpha_escape: Mapped[float] = mapped_column(Float)
    beta_scrap: Mapped[float] = mapped_column(Float)
    delta: Mapped[float] = mapped_column(Float)
    prevalence: Mapped[float] = mapped_column(Float)

    # the evidence
    n_cal_defect: Mapped[int] = mapped_column(Integer)
    n_cal_normal: Mapped[int] = mapped_column(Integer)
    k_escape: Mapped[int] = mapped_column(Integer)
    k_scrap: Mapped[int] = mapped_column(Integer)
    escape_upper_bound: Mapped[float] = mapped_column(Float)
    scrap_upper_bound: Mapped[float] = mapped_column(Float)
    escape_floor: Mapped[float] = mapped_column(Float)
    scrap_floor: Mapped[float] = mapped_column(Float)
    feasible: Mapped[bool] = mapped_column(Boolean, default=True)
    degenerate: Mapped[bool] = mapped_column(Boolean, default=False)
    warnings: Mapped[list] = mapped_column(JSON, default=list)

    # projected consequences at the stated prevalence
    projected_automation_rate: Mapped[float] = mapped_column(Float)
    projected_defer_rate: Mapped[float] = mapped_column(Float)

    # how many of the calibration labels came from human review rather than ground truth
    n_review_labels: Mapped[int] = mapped_column(Integer, default=0)

    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    superseded_by: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    model: Mapped[ModelRun] = relationship(back_populates="policies")
    runs: Mapped[list[Run]] = relationship(back_populates="policy")


class Run(Base):
    """One replay of the line."""

    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    policy_id: Mapped[int] = mapped_column(ForeignKey("policies.id"), index=True)
    object_name: Mapped[str] = mapped_column(String(64), index=True)
    units_requested: Mapped[int] = mapped_column(Integer)
    rate_per_min: Mapped[float] = mapped_column(Float)
    prevalence: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16), default="running", index=True)
    seed: Mapped[int] = mapped_column(Integer, default=0)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    policy: Mapped[Policy] = relationship(back_populates="runs")
    units: Mapped[list[Unit]] = relationship(back_populates="run")


class Unit(Base):
    """One inspected item.

    ``true_label`` exists only because this is a replay of a labelled dataset. On a real
    line it would be null until a human or a downstream failure supplied it -- which is
    exactly what the review flow does here.
    """

    __tablename__ = "units"
    __table_args__ = (UniqueConstraint("run_id", "sequence", name="uq_unit_run_seq"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), index=True)
    sequence: Mapped[int] = mapped_column(Integer)
    uid: Mapped[str] = mapped_column(String(255), index=True)
    object_name: Mapped[str] = mapped_column(String(64), index=True)
    image_rel: Mapped[str] = mapped_column(String(512))
    heatmap_rel: Mapped[str | None] = mapped_column(String(512), nullable=True)

    score: Mapped[float] = mapped_column(Float, index=True)
    decision: Mapped[str] = mapped_column(String(16), index=True)
    true_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    run: Mapped[Run] = relationship(back_populates="units")
    review: Mapped[Review | None] = relationship(back_populates="unit", uselist=False)


class Review(Base):
    """A human verdict on a deferred unit.

    ``blinded`` records whether the score and heatmap were hidden. It matters: an
    unblinded verdict is partly an echo of the model, so treating it as an independent
    label would let the model quietly validate itself. Only blinded reviews are eligible to
    enter the calibration set.
    """

    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    unit_id: Mapped[int] = mapped_column(ForeignKey("units.id"), unique=True, index=True)
    verdict: Mapped[int] = mapped_column(Integer)  # 1 == defect
    reviewer: Mapped[str] = mapped_column(String(64), default="operator")
    blinded: Mapped[bool] = mapped_column(Boolean, default=False)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    unit: Mapped[Unit] = relationship(back_populates="review")


class DriftSnapshot(Base):
    """Periodic comparison of live scores against the calibration distribution.

    A policy's guarantee is conditional on the score distribution it was fitted against.
    When the line drifts -- new lighting, a new supplier, a dirty lens -- the thresholds
    keep applying but the bound quietly stops holding. This table is how that becomes
    visible instead of silent.
    """

    __tablename__ = "drift_snapshots"

    id: Mapped[int] = mapped_column(primary_key=True)
    object_name: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("runs.id"), nullable=True)
    n_units: Mapped[int] = mapped_column(Integer)
    psi: Mapped[float] = mapped_column(Float)
    ks_statistic: Mapped[float] = mapped_column(Float)
    ks_pvalue: Mapped[float] = mapped_column(Float)
    alert: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
