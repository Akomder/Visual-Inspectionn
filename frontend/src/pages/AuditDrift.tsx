import { useQuery } from "@tanstack/react-query";

import { api } from "../api/client";
import { Callout, Empty, Panel, Stat, num, pct } from "../components/primitives";
import { useSession } from "../state";

/**
 * Whether the guarantee still describes reality.
 *
 * A policy's bound is conditional on the score distribution it was fitted against. When
 * the line changes — new lighting, a different supplier, a dirty lens — the thresholds keep
 * being applied and nothing errors. The numbers just quietly stop being true. This screen
 * is how that becomes visible.
 *
 * The reference is the calibration scores resampled to the line's prevalence, not the raw
 * calibration split. Comparing a 1–5% line against a ~50%-defective benchmark split would
 * flag the class-balance difference as drift on every healthy run.
 */
export default function AuditDrift() {
  const { objectName, runId } = useSession();

  const { data: drift, error } = useQuery({
    queryKey: ["drift", objectName, runId],
    queryFn: () => api.drift(objectName!, runId ?? undefined),
    enabled: !!objectName,
    refetchInterval: 10_000,
  });

  const { data: policies = [] } = useQuery({
    queryKey: ["policies", objectName],
    queryFn: () => api.policies(objectName ?? undefined),
    enabled: !!objectName,
  });

  if (!objectName) return <Empty>Select an object.</Empty>;
  if (error) return <Empty>{(error as Error).message}</Empty>;
  if (!drift) return <Empty>Loading…</Empty>;

  const toneFor = {
    stable: "info",
    moderate: "warn",
    significant: "danger",
    insufficient: "info",
  } as const;

  const agreement = drift.agreement;

  return (
    <div className="flex flex-col gap-4">
      <Callout tone={toneFor[drift.severity]}>{drift.message}</Callout>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat
          label="PSI"
          value={num(drift.psi, 3)}
          tone={drift.psi >= 0.25 ? "reject" : drift.psi >= 0.1 ? "defer" : "pass"}
          sub="<0.10 stable · 0.10–0.25 moderate · >0.25 significant"
        />
        <Stat
          label="KS statistic"
          value={num(drift.ks_statistic, 3)}
          sub={`p = ${
            drift.ks_pvalue < 1e-4 ? drift.ks_pvalue.toExponential(1) : num(drift.ks_pvalue, 4)
          }`}
        />
        <Stat
          label="Reference units"
          value={drift.n_reference.toLocaleString()}
          sub="calibration scores, resampled to the line's prevalence"
        />
        <Stat
          label="Live units"
          value={drift.n_live.toLocaleString()}
          tone={drift.n_distinct < 50 ? "defer" : "default"}
          sub={`${drift.n_distinct} distinct — the effective sample size`}
        />
      </div>

      <Panel
        title="Human–model agreement"
        subtitle="Every unit here was deferred, so the model declined to decide. What matters is whether the ordering inside the band still carries signal — if verdicts look random with respect to score, the band is badly placed."
      >
        {agreement.n === 0 ? (
          <p className="py-8 text-center text-sm text-steel-muted">
            No reviews recorded yet for this object.
          </p>
        ) : (
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Reviews" value={agreement.n} />
            <Stat
              label="Defect rate"
              value={pct(agreement.defect_rate)}
              sub="among deferred units"
            />
            <Stat
              label="Upper vs lower half"
              value={`${pct(agreement.defect_rate_upper_half, 0)} / ${pct(
                agreement.defect_rate_lower_half,
                0,
              )}`}
              sub="defect rate by score half"
            />
            <Stat
              label="Score–verdict correlation"
              value={num(agreement.rank_correlation, 3)}
              tone={
                agreement.rank_correlation != null && Math.abs(agreement.rank_correlation) < 0.1
                  ? "defer"
                  : "default"
              }
              sub="near zero means the band ordering is uninformative"
            />
          </div>
        )}
      </Panel>

      <Panel
        title="Policy history"
        subtitle="Policies are superseded, never edited. Each row records the evidence available when it was committed."
        bodyClassName="px-4 py-1"
      >
        {policies.length === 0 ? (
          <p className="py-8 text-center text-sm text-steel-muted">
            No policies committed yet.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] text-[12px]">
              <thead>
                <tr className="border-b border-steel-line text-left">
                  <th className="label py-2.5 font-semibold">#</th>
                  <th className="label py-2.5 font-semibold">Committed</th>
                  <th className="label py-2.5 text-right font-semibold">t_lo</th>
                  <th className="label py-2.5 text-right font-semibold">t_hi</th>
                  <th className="label py-2.5 text-right font-semibold">Ceiling</th>
                  <th className="label py-2.5 text-right font-semibold">Certified</th>
                  <th className="label py-2.5 text-right font-semibold">Cal defects</th>
                  <th className="label py-2.5 text-right font-semibold">Automation</th>
                  <th className="label py-2.5 pl-4 font-semibold">State</th>
                </tr>
              </thead>
              <tbody>
                {policies.map((p) => (
                  <tr
                    key={p.id}
                    className="border-b border-steel-line/60 transition-colors last:border-0 hover:bg-azure-50/60"
                  >
                    <td className="py-2.5 font-mono text-steel-muted">{p.id}</td>
                    <td className="py-2.5 text-steel-body">
                      {new Date(p.created_at).toLocaleString()}
                    </td>
                    <td className="tnum py-2.5 text-right font-mono text-pass-text">
                      {num(p.t_lo, 3)}
                    </td>
                    <td className="tnum py-2.5 text-right font-mono text-reject-text">
                      {num(p.t_hi, 3)}
                    </td>
                    <td className="tnum py-2.5 text-right font-mono">
                      {pct(p.alpha_escape, 2)}
                    </td>
                    <td className="tnum py-2.5 text-right font-mono">
                      {pct(p.escape_upper_bound, 2)}
                    </td>
                    <td className="tnum py-2.5 text-right font-mono">
                      {p.n_cal_defect}
                      {p.n_review_labels > 0 && (
                        <span className="text-azure-600"> +{p.n_review_labels}</span>
                      )}
                    </td>
                    <td className="tnum py-2.5 text-right font-mono">
                      {pct(p.projected_automation_rate)}
                    </td>
                    <td className="py-2.5 pl-4">
                      <span
                        className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-medium ${
                          !p.feasible
                            ? "border-reject-line bg-reject-bg text-reject-text"
                            : p.active
                              ? "border-pass-line bg-pass-bg text-pass-text"
                              : "border-steel-line bg-steel-sunken text-steel-muted"
                        }`}
                      >
                        {!p.feasible ? "uncertifiable" : p.active ? "active" : "superseded"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
