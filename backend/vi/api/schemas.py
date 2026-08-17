"""Request/response models for the API.

These are the contract the frontend codes against. Field names deliberately keep the
distinction between class-conditional rates (prevalence-free, estimated from data) and
per-unit projections (derived from an assumed prevalence) visible in the wire format, so
the UI cannot accidentally present one as the other.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- #
# Objects & models
# --------------------------------------------------------------------------- #


class SplitCounts(BaseModel):
    normal: int
    anomaly: int


class ObjectSummary(BaseModel):
    name: str
    has_model: bool
    has_scores: bool
    counts: dict[str, SplitCounts]
    achievable_escape_floor: float | None = Field(
        None,
        description="Tightest escape rate certifiable from this object's calibration "
        "defects. No policy can claim a lower value at any threshold.",
    )
    achievable_scrap_floor: float | None = None


class ModelSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: int | None = None
    object_name: str
    backbone: str
    layers: list[str]
    bank_size: int
    embed_dim: int
    coreset_ratio: float
    image_auroc: float | None = None
    average_precision: float | None = None
    pixel_auroc: float | None = None
    pixel_pro: float | None = None
    ms_per_image: float | None = None


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


class PolicySimulateRequest(BaseModel):
    object_name: str
    alpha_escape: float = Field(0.05, gt=0, lt=1)
    beta_scrap: float = Field(0.02, gt=0, lt=1)
    delta: float = Field(0.05, gt=0, lt=1)
    prevalence: float = Field(0.03, ge=0, le=1)
    include_review_labels: bool = Field(
        True,
        description="Fold blinded human review verdicts into the calibration set. This is "
        "what tightens the achievable floor as the line runs.",
    )


class ThresholdEvidence(BaseModel):
    threshold: float
    n: int
    k: int
    empirical_risk: float
    risk_upper_bound: float
    ceiling: float
    floor: float
    feasible: bool


class ProjectionOut(BaseModel):
    prevalence: float
    escape_rate: float | None
    scrap_rate: float | None
    automation_rate: float
    defer_rate: float
    escapes_per_10k: float
    scrapped_good_per_10k: float
    escape_upper_bound: float
    scrap_upper_bound: float
    n_defect: int
    n_normal: int
    reviewers_at_600_uph: float


class RiskCoveragePoint(BaseModel):
    t_lo: float
    automation_rate: float
    escape_rate: float
    escape_upper_bound: float


class PolicySimulateResponse(BaseModel):
    object_name: str
    t_lo: float
    t_hi: float
    feasible: bool
    degenerate: bool
    warnings: list[str]
    pass_evidence: ThresholdEvidence
    reject_evidence: ThresholdEvidence
    calibration: ProjectionOut
    holdout: ProjectionOut | None = Field(
        None,
        description="The same policy on the held-out test split -- never used for fitting. "
        "If the guarantee fails here, the policy is not trustworthy.",
    )
    risk_coverage: list[RiskCoveragePoint]
    score_histogram: dict[str, list[float]]
    n_review_labels: int = 0


class PolicyCommitRequest(PolicySimulateRequest):
    pass


class PolicyOut(BaseModel):
    id: int
    object_name: str
    t_lo: float
    t_hi: float
    alpha_escape: float
    beta_scrap: float
    delta: float
    prevalence: float
    n_cal_defect: int
    n_cal_normal: int
    escape_upper_bound: float
    scrap_upper_bound: float
    escape_floor: float
    scrap_floor: float
    feasible: bool
    degenerate: bool
    warnings: list[str]
    projected_automation_rate: float
    projected_defer_rate: float
    n_review_labels: int
    active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# --------------------------------------------------------------------------- #
# Runs & units
# --------------------------------------------------------------------------- #


class RunCreateRequest(BaseModel):
    object_name: str
    policy_id: int
    n_units: int = Field(500, gt=0, le=20000)
    rate_per_min: float = Field(60.0, gt=0, le=6000)
    prevalence: float = Field(0.03, ge=0, le=1)
    seed: int = 0


class RunOut(BaseModel):
    id: int
    object_name: str
    policy_id: int
    units_requested: int
    rate_per_min: float
    prevalence: float
    status: str
    started_at: datetime
    finished_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


class UnitOut(BaseModel):
    id: int
    run_id: int
    sequence: int
    uid: str
    object_name: str
    score: float
    decision: str
    true_label: int | None
    image_url: str
    heatmap_url: str | None
    reviewed: bool = False
    review_verdict: int | None = None
    created_at: datetime


class RunStats(BaseModel):
    run_id: int
    total: int
    auto_pass: int
    auto_reject: int
    deferred: int
    reviewed: int
    pending_review: int
    automation_rate: float
    escapes_observed: int = Field(
        0, description="Auto-passed units whose ground truth is defective."
    )
    escape_rate_observed: float | None = None
    escape_ceiling: float


class ReviewRequest(BaseModel):
    verdict: int = Field(..., ge=0, le=1, description="1 == defect")
    reviewer: str = "operator"
    blinded: bool = False
    duration_ms: float | None = None
    notes: str | None = None


class ReviewOut(BaseModel):
    id: int
    unit_id: int
    verdict: int
    reviewer: str
    blinded: bool
    duration_ms: float | None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# --------------------------------------------------------------------------- #
# Eval & drift
# --------------------------------------------------------------------------- #


class EvalResponse(BaseModel):
    object_name: str
    image_auroc: float
    average_precision: float
    n_normal: int
    n_defect: int
    score_histogram: dict[str, list[float]]
    counts: dict[str, SplitCounts]
    model: ModelSummary | None = None


class DriftResponse(BaseModel):
    object_name: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    n_reference: int
    n_live: int
    n_distinct: int
    alert: bool
    severity: str
    message: str
    agreement: dict
