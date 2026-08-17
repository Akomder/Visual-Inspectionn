import type {
  DriftResult,
  EvalResult,
  ObjectSummary,
  PolicyRecord,
  PolicySimulation,
  RunRecord,
  RunStats,
  UnitRecord,
} from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    // FastAPI puts the useful message in `detail`; surface it rather than a bare status,
    // since most failures here are actionable ("run build_model.py first").
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

export interface PolicyParams {
  object_name: string;
  alpha_escape: number;
  beta_scrap: number;
  delta: number;
  prevalence: number;
  include_review_labels?: boolean;
}

export const api = {
  health: () => request<{ status: string; device: string }>("/api/health"),

  objects: () => request<ObjectSummary[]>("/api/objects"),

  simulatePolicy: (params: PolicyParams) =>
    request<PolicySimulation>("/api/policy/simulate", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  commitPolicy: (params: PolicyParams) =>
    request<PolicyRecord>("/api/policy/commit", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  policies: (objectName?: string, activeOnly = false) => {
    const q = new URLSearchParams();
    if (objectName) q.set("object_name", objectName);
    if (activeOnly) q.set("active_only", "true");
    return request<PolicyRecord[]>(`/api/policies?${q}`);
  },

  createRun: (body: {
    object_name: string;
    policy_id: number;
    n_units: number;
    rate_per_min: number;
    prevalence: number;
    seed?: number;
  }) => request<RunRecord>("/api/runs", { method: "POST", body: JSON.stringify(body) }),

  runs: (objectName?: string) =>
    request<RunRecord[]>(`/api/runs${objectName ? `?object_name=${objectName}` : ""}`),

  run: (id: number) => request<RunRecord>(`/api/runs/${id}`),
  stopRun: (id: number) => request<RunRecord>(`/api/runs/${id}/stop`, { method: "POST" }),
  runStats: (id: number) => request<RunStats>(`/api/runs/${id}/stats`),

  queue: (params: { object_name?: string; run_id?: number; sort?: string; limit?: number }) => {
    const q = new URLSearchParams();
    if (params.object_name) q.set("object_name", params.object_name);
    if (params.run_id) q.set("run_id", String(params.run_id));
    if (params.sort) q.set("sort", params.sort);
    if (params.limit) q.set("limit", String(params.limit));
    return request<UnitRecord[]>(`/api/queue?${q}`);
  },

  unit: (id: number) => request<UnitRecord>(`/api/units/${id}`),

  review: (
    id: number,
    body: { verdict: number; blinded: boolean; duration_ms?: number; notes?: string },
  ) =>
    request<{ id: number }>(`/api/units/${id}/review`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  undoReview: (id: number) =>
    request<void>(`/api/units/${id}/review`, { method: "DELETE" }),

  evaluate: (objectName: string) => request<EvalResult>(`/api/eval/${objectName}`),

  drift: (objectName: string, runId?: number) =>
    request<DriftResult>(`/api/drift/${objectName}${runId ? `?run_id=${runId}` : ""}`),
};
