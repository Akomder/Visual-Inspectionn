export type Decision = "auto_pass" | "auto_reject" | "defer";

export interface SplitCounts {
  normal: number;
  anomaly: number;
}

export interface ObjectSummary {
  name: string;
  has_model: boolean;
  has_scores: boolean;
  counts: Record<string, SplitCounts>;
  /** Tightest escape rate certifiable from this object's calibration defects. */
  achievable_escape_floor: number | null;
  achievable_scrap_floor: number | null;
}

export interface ThresholdEvidence {
  threshold: number;
  n: number;
  k: number;
  empirical_risk: number;
  risk_upper_bound: number;
  ceiling: number;
  floor: number;
  feasible: boolean;
}

export interface Projection {
  prevalence: number;
  /** Class-conditional, prevalence-free. null when unestimable. */
  escape_rate: number | null;
  scrap_rate: number | null;
  automation_rate: number;
  defer_rate: number;
  /** Derived using the assumed prevalence -- not measured. */
  escapes_per_10k: number;
  scrapped_good_per_10k: number;
  escape_upper_bound: number;
  scrap_upper_bound: number;
  n_defect: number;
  n_normal: number;
  reviewers_at_600_uph: number;
}

export interface RiskCoveragePoint {
  t_lo: number;
  automation_rate: number;
  escape_rate: number;
  escape_upper_bound: number;
}

export interface PolicySimulation {
  object_name: string;
  t_lo: number;
  t_hi: number;
  feasible: boolean;
  degenerate: boolean;
  warnings: string[];
  pass_evidence: ThresholdEvidence;
  reject_evidence: ThresholdEvidence;
  calibration: Projection;
  holdout: Projection | null;
  risk_coverage: RiskCoveragePoint[];
  score_histogram: { bin_edges: number[]; normal: number[]; defect: number[] };
  n_review_labels: number;
}

export interface PolicyRecord {
  id: number;
  object_name: string;
  t_lo: number;
  t_hi: number;
  alpha_escape: number;
  beta_scrap: number;
  delta: number;
  prevalence: number;
  n_cal_defect: number;
  n_cal_normal: number;
  escape_upper_bound: number;
  scrap_upper_bound: number;
  escape_floor: number;
  scrap_floor: number;
  feasible: boolean;
  degenerate: boolean;
  warnings: string[];
  projected_automation_rate: number;
  projected_defer_rate: number;
  n_review_labels: number;
  active: boolean;
  created_at: string;
}

export interface RunRecord {
  id: number;
  object_name: string;
  policy_id: number;
  units_requested: number;
  rate_per_min: number;
  prevalence: number;
  status: string;
  started_at: string;
  finished_at: string | null;
}

export interface RunStats {
  run_id: number;
  total: number;
  auto_pass: number;
  auto_reject: number;
  deferred: number;
  reviewed: number;
  pending_review: number;
  automation_rate: number;
  escapes_observed: number;
  escape_rate_observed: number | null;
  escape_ceiling: number;
}

export interface UnitRecord {
  id: number;
  run_id: number;
  sequence: number;
  uid: string;
  object_name: string;
  score: number;
  decision: Decision;
  true_label: number | null;
  image_url: string;
  heatmap_url: string | null;
  reviewed: boolean;
  review_verdict: number | null;
  created_at: string;
}

export interface EvalResult {
  object_name: string;
  image_auroc: number;
  average_precision: number;
  n_normal: number;
  n_defect: number;
  score_histogram: { bin_edges: number[]; normal: number[]; defect: number[] };
  counts: Record<string, SplitCounts>;
}

export interface DriftResult {
  object_name: string;
  psi: number;
  ks_statistic: number;
  ks_pvalue: number;
  n_reference: number;
  n_live: number;
  /** Distinct live scores — the effective sample size for a distribution comparison. */
  n_distinct: number;
  alert: boolean;
  severity: "stable" | "moderate" | "significant" | "insufficient";
  message: string;
  agreement: {
    n: number;
    defect_rate?: number;
    defect_rate_upper_half?: number | null;
    defect_rate_lower_half?: number | null;
    median_score?: number;
    rank_correlation?: number | null;
  };
}

/** Live event from /ws/runs/{id}. */
export interface UnitEvent {
  type: "unit" | "run_finished" | "run_stopped" | "run_failed" | "heartbeat";
  run_id: number;
  unit_id?: number;
  sequence?: number;
  uid?: string;
  score?: number;
  decision?: Decision;
  true_label?: number | null;
  image_url?: string;
  heatmap_url?: string | null;
  totals?: Record<Decision, number>;
  escapes_observed?: number;
}
