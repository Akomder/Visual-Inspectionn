import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "../api/client";
import type { ObjectSummary, Projection, ThresholdEvidence } from "../api/types";
import { CHART, Callout, Empty, Panel, Row, Stat, num, pct } from "../components/primitives";
import { useSession } from "../state";

/**
 * Where the automation/risk tradeoff is set.
 *
 * The central control is the escape ceiling, and the central constraint is that it cannot
 * be dragged below the achievable floor — the tightest bound the calibration set can
 * support. Rendering that as a hard wall rather than letting the user request 0.1% and
 * quietly returning something unsupportable is the whole point of the screen.
 */
export default function PolicyStudio() {
  const { objectName } = useSession();
  const qc = useQueryClient();

  const [alpha, setAlpha] = useState(0.05);
  const [beta, setBeta] = useState(0.02);
  const [delta, setDelta] = useState(0.05);
  const [prevalence, setPrevalence] = useState(0.03);
  const [useReviews, setUseReviews] = useState(true);

  const { data: objects = [] } = useQuery({ queryKey: ["objects"], queryFn: api.objects });
  const summary: ObjectSummary | undefined = objects.find((o) => o.name === objectName);
  const escapeFloor = summary?.achievable_escape_floor ?? 0;
  const scrapFloor = summary?.achievable_scrap_floor ?? 0;

  // Never leave the sliders somewhere the data cannot support.
  useEffect(() => {
    if (escapeFloor && alpha < escapeFloor) setAlpha(Number(escapeFloor.toFixed(4)));
  }, [escapeFloor]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (scrapFloor && beta < scrapFloor) setBeta(Number(scrapFloor.toFixed(4)));
  }, [scrapFloor]); // eslint-disable-line react-hooks/exhaustive-deps

  const params = {
    object_name: objectName ?? "",
    alpha_escape: alpha,
    beta_scrap: beta,
    delta,
    prevalence,
    include_review_labels: useReviews,
  };

  const { data: sim, error } = useQuery({
    queryKey: ["simulate", params],
    queryFn: () => api.simulatePolicy(params),
    enabled: !!objectName,
  });

  const commit = useMutation({
    mutationFn: () => api.commitPolicy(params),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["policies"] }),
  });

  if (!objectName) return <Empty>Select an object.</Empty>;
  if (error) return <Empty>{(error as Error).message}</Empty>;

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[350px_minmax(0,1fr)]">
      <div className="flex flex-col gap-3">
        <Panel
          title="Risk ceilings"
          subtitle="Thresholds are chosen to maximise automation subject to these."
        >
          <div className="space-y-6">
            <Slider
              label="Escape ceiling"
              hint="P(auto-pass | defect). Defects the automation is allowed to ship."
              value={alpha}
              min={Math.max(escapeFloor, 0.0005)}
              max={0.5}
              step={0.0005}
              floor={escapeFloor}
              floorNote={`Floor ${pct(escapeFloor, 2)} — ${
                summary?.counts?.cal?.anomaly ?? 0
              } calibration defects`}
              onChange={setAlpha}
            />
            <Slider
              label="False-scrap ceiling"
              hint="P(auto-reject | normal). Good units the automation may destroy."
              value={beta}
              min={Math.max(scrapFloor, 0.0005)}
              max={0.5}
              step={0.0005}
              floor={scrapFloor}
              floorNote={`Floor ${pct(scrapFloor, 2)} — ${
                summary?.counts?.cal?.normal ?? 0
              } calibration normals`}
              onChange={setBeta}
            />
            <Slider
              label="Confidence (δ)"
              hint="Bounds hold with probability 1 − δ."
              value={delta}
              min={0.01}
              max={0.2}
              step={0.01}
              onChange={setDelta}
            />
            <Slider
              label="Assumed prevalence"
              hint="Line defect rate. Used to project workload — never to fit thresholds."
              value={prevalence}
              min={0.001}
              max={0.3}
              step={0.001}
              onChange={setPrevalence}
            />

            <label className="flex cursor-pointer items-start gap-2.5 rounded-md border border-steel-line bg-steel-sunken px-3 py-2.5 text-[12px] text-steel-body">
              <input
                type="checkbox"
                checked={useReviews}
                onChange={(e) => setUseReviews(e.target.checked)}
                className="mt-0.5 h-3.5 w-3.5 accent-azure-500"
              />
              <span>
                <span className="font-medium text-steel-ink">
                  Include blinded review labels
                </span>
                {sim && (
                  <span className="mt-0.5 block text-[11px] text-steel-muted">
                    {sim.n_review_labels} accumulated — these are what tighten the floor as
                    the line runs
                  </span>
                )}
              </span>
            </label>
          </div>
        </Panel>

        <button
          onClick={() => commit.mutate()}
          disabled={commit.isPending || !sim}
          className="btn btn-primary py-2.5 text-[14px]"
        >
          {commit.isPending ? "Committing…" : "Commit policy"}
        </button>
        {commit.isSuccess && (
          <Callout tone="info">
            Committed as policy #{commit.data.id}. The previous policy was superseded, not
            overwritten — both remain on the audit trail.
          </Callout>
        )}
      </div>

      <div className="flex min-w-0 flex-col gap-3">
        {sim && (
          <>
            {sim.warnings.map((w, i) => (
              <Callout key={i} tone={sim.feasible ? "warn" : "danger"}>
                {w}
              </Callout>
            ))}

            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <Stat
                label="Automation"
                value={pct(sim.calibration.automation_rate)}
                tone="azure"
                sub={`${pct(sim.calibration.defer_rate)} to humans`}
              />
              <Stat
                label="Escapes / 10k"
                value={sim.calibration.escapes_per_10k.toFixed(1)}
                tone="reject"
                sub={`at ${pct(prevalence)} prevalence`}
              />
              <Stat
                label="Good scrapped / 10k"
                value={sim.calibration.scrapped_good_per_10k.toFixed(1)}
                tone="defer"
              />
              <Stat
                label="Reviewers"
                value={sim.calibration.reviewers_at_600_uph.toFixed(2)}
                sub="at 600 units/h, 20 s each"
              />
            </div>

            <Panel
              title="Risk–coverage"
              subtitle="Sweeping the auto-pass threshold. The shaded band is the upper confidence bound — the gap between it and the point estimate is how much apparent headroom the sample size does not actually support."
            >
              <ResponsiveContainer width="100%" height={270}>
                <ComposedChart
                  data={sim.risk_coverage.map((p) => ({
                    automation: p.automation_rate * 100,
                    escape: p.escape_rate * 100,
                    bound: p.escape_upper_bound * 100,
                  }))}
                  margin={{ top: 8, right: 14, bottom: 20, left: 2 }}
                >
                  <CartesianGrid stroke={CHART.grid} vertical={false} />
                  <XAxis
                    dataKey="automation"
                    type="number"
                    domain={["dataMin", "dataMax"]}
                    tick={CHART.tick}
                    tickLine={false}
                    axisLine={{ stroke: CHART.grid }}
                    tickFormatter={(v) => `${v.toFixed(0)}%`}
                    label={{
                      value: "automation rate",
                      position: "insideBottom",
                      offset: -12,
                      ...CHART.axisLabel,
                    }}
                  />
                  <YAxis
                    tick={CHART.tick}
                    tickLine={false}
                    axisLine={false}
                    tickFormatter={(v) => `${v.toFixed(0)}%`}
                    label={{
                      value: "escape rate",
                      angle: -90,
                      position: "insideLeft",
                      ...CHART.axisLabel,
                    }}
                  />
                  <Tooltip
                    contentStyle={CHART.tooltip}
                    formatter={(v: number, name) => [`${v.toFixed(2)}%`, name]}
                    labelFormatter={(v: number) => `automation ${v.toFixed(1)}%`}
                  />
                  <Area
                    dataKey="bound"
                    name="upper bound"
                    stroke={CHART.bound}
                    fill={CHART.bound}
                    fillOpacity={0.14}
                    strokeWidth={1.25}
                  />
                  <Line
                    dataKey="escape"
                    name="observed"
                    stroke={CHART.series}
                    dot={false}
                    strokeWidth={2.25}
                  />
                  <ReferenceLine
                    y={alpha * 100}
                    stroke={CHART.ceiling}
                    strokeDasharray="5 3"
                    label={{
                      value: `ceiling ${pct(alpha, 2)}`,
                      fill: CHART.ceiling,
                      fontSize: 10,
                      position: "insideTopRight",
                    }}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </Panel>

            <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
              <ProjectionCard
                title="Calibration"
                subtitle="Thresholds were fitted here, so these numbers flatter the policy by construction."
                projection={sim.calibration}
                ceiling={alpha}
              />
              {sim.holdout && (
                <ProjectionCard
                  title="Held-out test"
                  subtitle="Never seen by the fit. This is the number that decides whether the guarantee is real."
                  projection={sim.holdout}
                  ceiling={alpha}
                  emphasise
                />
              )}
            </div>

            <Panel title="Threshold evidence">
              <div className="grid grid-cols-1 gap-x-8 gap-y-5 text-[12px] md:grid-cols-2">
                <Evidence
                  title="Auto-pass threshold"
                  value={num(sim.t_lo, 4)}
                  e={sim.pass_evidence}
                  unit="defects"
                  tone="text-pass-text"
                />
                <Evidence
                  title="Auto-reject threshold"
                  value={num(sim.t_hi, 4)}
                  e={sim.reject_evidence}
                  unit="normals"
                  tone="text-reject-text"
                />
              </div>
            </Panel>
          </>
        )}
      </div>
    </div>
  );
}

function Slider({
  label,
  hint,
  value,
  min,
  max,
  step,
  floor,
  floorNote,
  onChange,
}: {
  label: string;
  hint: string;
  value: number;
  min: number;
  max: number;
  step: number;
  floor?: number;
  floorNote?: string;
  onChange: (v: number) => void;
}) {
  const atFloor = floor != null && floor > 0 && value <= floor + 1e-9;
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="label">{label}</span>
        <span className="tnum font-mono text-[15px] font-semibold text-steel-ink">
          {pct(value, 2)}
        </span>
      </div>
      <p className="mb-2 mt-1 text-[11px] leading-snug text-steel-muted">{hint}</p>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
        aria-label={label}
      />
      {floor != null && floor > 0 && (
        <p
          className={`mt-1.5 flex items-center gap-1.5 text-[10px] ${
            atFloor ? "font-medium text-defer-text" : "text-steel-muted"
          }`}
        >
          <span aria-hidden className="inline-block h-2.5 w-[3px] rounded-sm bg-defer-dot" />
          {floorNote}
          {atFloor && " · at the limit of what this data can certify"}
        </p>
      )}
    </div>
  );
}

function ProjectionCard({
  title,
  subtitle,
  projection,
  ceiling,
  emphasise = false,
}: {
  title: string;
  subtitle: string;
  projection: Projection;
  ceiling: number;
  emphasise?: boolean;
}) {
  const holds = projection.escape_rate == null || projection.escape_rate <= ceiling;
  return (
    <Panel
      title={title}
      subtitle={subtitle}
      className={emphasise ? "ring-1 ring-azure-200" : ""}
      right={
        <span
          className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium ${
            holds
              ? "border-pass-line bg-pass-bg text-pass-text"
              : "border-reject-line bg-reject-bg text-reject-text"
          }`}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${holds ? "bg-pass-dot" : "bg-reject-dot"}`}
          />
          {holds ? "holds" : "violated"}
        </span>
      }
    >
      <dl className="text-[12px]">
        <Row
          label="Escape rate"
          value={pct(projection.escape_rate, 2)}
          hint={`UCB ${pct(projection.escape_upper_bound, 2)} · n=${projection.n_defect}`}
        />
        <Row
          label="False-scrap rate"
          value={pct(projection.scrap_rate, 2)}
          hint={`UCB ${pct(projection.scrap_upper_bound, 2)} · n=${projection.n_normal}`}
        />
        <Row label="Automation" value={pct(projection.automation_rate)} />
        <Row label="Deferred" value={pct(projection.defer_rate)} />
      </dl>
    </Panel>
  );
}

function Evidence({
  title,
  value,
  e,
  unit,
  tone,
}: {
  title: string;
  value: string;
  e: ThresholdEvidence;
  unit: string;
  tone: string;
}) {
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-2">
        <span className="label">{title}</span>
        <span className={`tnum font-mono text-[15px] font-semibold ${tone}`}>{value}</span>
      </div>
      <dl>
        <Row label="Violations" value={`${e.k} / ${e.n} ${unit}`} />
        <Row label="Empirical risk" value={pct(e.empirical_risk, 2)} />
        <Row label="Upper bound" value={pct(e.risk_upper_bound, 2)} />
        <Row label="Achievable floor" value={pct(e.floor, 2)} />
      </dl>
    </div>
  );
}
