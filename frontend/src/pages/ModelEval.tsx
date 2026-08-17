import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "../api/client";
import { CHART, Empty, Panel, Stat, num, pct } from "../components/primitives";
import { useSession } from "../state";

/**
 * Detection quality, kept deliberately separate from the policy screen.
 *
 * AUROC is threshold-free: it says the score ranks defects above normals, not that any
 * particular gate is safe. The histogram below it is the more operationally honest view —
 * the region where the two distributions overlap *is* the deferral band, which makes the
 * reason for human review visible rather than asserted.
 */
export default function ModelEval() {
  const { objectName } = useSession();

  const { data: evaluation, error } = useQuery({
    queryKey: ["eval", objectName],
    queryFn: () => api.evaluate(objectName!),
    enabled: !!objectName,
  });

  const { data: policies = [] } = useQuery({
    queryKey: ["policies", objectName, "active"],
    queryFn: () => api.policies(objectName ?? undefined, true),
    enabled: !!objectName,
  });
  const policy = policies[0];

  if (!objectName) return <Empty>Select an object.</Empty>;
  if (error) return <Empty>{(error as Error).message}</Empty>;
  if (!evaluation) return <Empty>Loading…</Empty>;

  const hist = evaluation.score_histogram;
  const bars = hist.bin_edges.slice(0, -1).map((edge, i) => ({
    score: (edge + hist.bin_edges[i + 1]) / 2,
    normal: hist.normal[i],
    defect: hist.defect[i],
  }));

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat
          label="Image AUROC"
          value={num(evaluation.image_auroc, 4)}
          tone="azure"
          sub="ranking quality, threshold-free"
        />
        <Stat
          label="Average precision"
          value={num(evaluation.average_precision, 4)}
          sub="more informative than AUROC when defects are rare"
        />
        <Stat label="Normal images" value={evaluation.n_normal} tone="pass" />
        <Stat label="Defective images" value={evaluation.n_defect} tone="reject" />
      </div>

      <Panel
        title="Score distributions"
        subtitle="Normal versus defective, sharing one binning. Where they overlap, no threshold can separate them — that overlap is exactly what the deferral band exists to absorb."
        right={
          <div className="flex items-center gap-3 text-[11px] text-steel-body">
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-sm bg-pass-dot" /> normal
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-sm bg-reject-dot" /> defect
            </span>
          </div>
        }
      >
        <ResponsiveContainer width="100%" height={310}>
          <BarChart data={bars} margin={{ top: 8, right: 14, bottom: 20, left: 2 }}>
            <CartesianGrid stroke={CHART.grid} vertical={false} />
            <XAxis
              dataKey="score"
              tick={CHART.tick}
              tickLine={false}
              axisLine={{ stroke: CHART.grid }}
              tickFormatter={(v: number) => v.toFixed(1)}
              label={{
                value: "anomaly score",
                position: "insideBottom",
                offset: -12,
                ...CHART.axisLabel,
              }}
            />
            <YAxis tick={CHART.tick} tickLine={false} axisLine={false} />
            <Tooltip
              contentStyle={CHART.tooltip}
              cursor={{ fill: "rgba(30,139,222,0.06)" }}
              labelFormatter={(v: number) => `score ≈ ${v.toFixed(3)}`}
            />
            {policy && (
              <ReferenceArea
                x1={policy.t_lo}
                x2={policy.t_hi}
                fill={CHART.bound}
                fillOpacity={0.12}
                stroke={CHART.bound}
                strokeOpacity={0.4}
                label={{ value: "deferral band", fill: "#9A5B06", fontSize: 10 }}
              />
            )}
            <Bar dataKey="normal" fill={CHART.normal} fillOpacity={0.85} name="normal" />
            <Bar dataKey="defect" fill={CHART.defect} fillOpacity={0.85} name="defect" />
          </BarChart>
        </ResponsiveContainer>
      </Panel>

      <Panel
        title="Data splits"
        subtitle="Train builds the memory bank. Calibration fits the thresholds. Test is held out — the only honest estimate of how the gate behaves on units it has never seen."
        bodyClassName="px-4 py-1"
      >
        <table className="w-full text-[12px]">
          <thead>
            <tr className="border-b border-steel-line text-left">
              <th className="label py-2.5 font-semibold">Split</th>
              <th className="label py-2.5 text-right font-semibold">Normal</th>
              <th className="label py-2.5 text-right font-semibold">Defective</th>
              <th className="label py-2.5 pl-5 font-semibold">Role</th>
            </tr>
          </thead>
          <tbody>
            {(["train", "cal", "test"] as const).map((split) => {
              const c = evaluation.counts[split];
              if (!c) return null;
              return (
                <tr key={split} className="border-b border-steel-line/60 last:border-0">
                  <td className="py-2.5 font-medium capitalize text-steel-ink">{split}</td>
                  <td className="tnum py-2.5 text-right font-mono">{c.normal}</td>
                  <td className="tnum py-2.5 text-right font-mono">{c.anomaly}</td>
                  <td className="py-2.5 pl-5 text-steel-muted">
                    {split === "train"
                      ? "memory bank (normals only)"
                      : split === "cal"
                        ? `threshold fitting — ${c.anomaly} defects cap the tightest certifiable escape rate`
                        : "held-out evaluation and line replay"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Panel>

      {policy && (
        <Panel title="Active policy" subtitle="What is currently gating this object.">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Auto-pass below" value={num(policy.t_lo, 3)} tone="pass" />
            <Stat label="Auto-reject above" value={num(policy.t_hi, 3)} tone="reject" />
            <Stat
              label="Certified escape"
              value={pct(policy.escape_upper_bound, 2)}
              sub={`ceiling ${pct(policy.alpha_escape, 2)}`}
            />
            <Stat
              label="Projected automation"
              value={pct(policy.projected_automation_rate)}
              tone="azure"
              sub={`at ${pct(policy.prevalence)} prevalence`}
            />
          </div>
        </Panel>
      )}
    </div>
  );
}
