import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api } from "../api/client";
import type { PolicyRecord } from "../api/types";
import { useRunSocket } from "../hooks/useRunSocket";
import { Callout, DECISION_META, Empty, Panel, Stat, pct } from "../components/primitives";
import { useSession } from "../state";

/**
 * What a line supervisor watches.
 *
 * The headline is automation rate, but the tile directly beside it is escapes-observed
 * against the certified ceiling — because automation rate alone is the metric you can
 * always improve by taking more risk, and showing it without its cost would be misleading.
 */
export default function LineMonitor() {
  const { objectName, runId, setRunId } = useSession();
  const qc = useQueryClient();

  const [rate, setRate] = useState(60);
  const [nUnits, setNUnits] = useState(500);
  const [prevalence, setPrevalence] = useState(0.03);

  const { data: policies = [] } = useQuery({
    queryKey: ["policies", objectName, "active"],
    queryFn: () => api.policies(objectName ?? undefined, true),
    enabled: !!objectName,
  });
  const policy: PolicyRecord | undefined = policies[0];

  const { data: run } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.run(runId!),
    enabled: runId != null,
    refetchInterval: 4_000,
  });

  const { data: stats } = useQuery({
    queryKey: ["runStats", runId],
    queryFn: () => api.runStats(runId!),
    enabled: runId != null,
    refetchInterval: 3_000,
  });

  const live = useRunSocket(runId);

  const start = useMutation({
    mutationFn: () =>
      api.createRun({
        object_name: objectName!,
        policy_id: policy!.id,
        n_units: nUnits,
        rate_per_min: rate,
        prevalence,
        seed: Math.floor(Math.random() * 1e6),
      }),
    onSuccess: (r) => {
      setRunId(r.id);
      qc.invalidateQueries({ queryKey: ["runs"] });
    },
  });

  const stop = useMutation({
    mutationFn: () => api.stopRun(runId!),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["run", runId] }),
  });

  if (!objectName) return <Empty>Select an object to monitor.</Empty>;

  if (!policy) {
    return (
      <Empty>
        <p className="mb-2 text-base font-semibold text-steel-ink">
          No active policy for {objectName}
        </p>
        <p>
          A run needs thresholds to route against. Fit and commit one in Policy Studio first.
        </p>
      </Empty>
    );
  }

  const total = live.totals.auto_pass + live.totals.auto_reject + live.totals.defer;
  const automated = live.totals.auto_pass + live.totals.auto_reject;
  const isRunning = run?.status === "running" && !live.finished;
  const overCeiling =
    stats?.escape_rate_observed != null && stats.escape_rate_observed > policy.alpha_escape;

  return (
    <div className="flex flex-col gap-4">
      <Panel
        title="Run control"
        subtitle="Replays held-out units at the stated rate and prevalence. Calibration images are never replayed — they set the thresholds."
        right={
          isRunning ? (
            <button onClick={() => stop.mutate()} className="btn">
              Stop run
            </button>
          ) : (
            <button
              onClick={() => start.mutate()}
              disabled={start.isPending}
              className="btn btn-primary"
            >
              Start run
            </button>
          )
        }
      >
        <div className="grid grid-cols-2 gap-5 md:grid-cols-4">
          <Field label="Units" value={nUnits} onChange={setNUnits} min={1} max={20000} step={50} />
          <Field
            label="Units / min"
            value={rate}
            onChange={setRate}
            min={1}
            max={6000}
            step={10}
          />
          <div>
            <div className="label mb-2">Prevalence</div>
            <input
              type="range"
              min={0.001}
              max={0.25}
              step={0.001}
              value={prevalence}
              onChange={(e) => setPrevalence(Number(e.target.value))}
              className="w-full"
              disabled={isRunning}
            />
            <div className="tnum mt-1.5 font-mono text-[11px] text-steel-body">
              {pct(prevalence, 1)} defective
            </div>
          </div>
          <div>
            <div className="label mb-2">Status</div>
            <div className="flex items-center gap-2 text-sm text-steel-ink">
              <span className="relative flex h-2 w-2">
                {isRunning && (
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-pass-dot opacity-70" />
                )}
                <span
                  className={`relative inline-flex h-2 w-2 rounded-full ${
                    isRunning ? "bg-pass-dot" : "bg-steel-line-strong"
                  }`}
                />
              </span>
              <span className="capitalize">{run?.status ?? "idle"}</span>
              {runId != null && (
                <span className="font-mono text-[11px] text-steel-muted">#{runId}</span>
              )}
            </div>
          </div>
        </div>
      </Panel>

      {runId == null ? (
        <Empty>Start a run to see units arrive.</Empty>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <Stat
              label="Automation rate"
              value={pct(total ? automated / total : 0)}
              tone="azure"
              sub={`${automated} of ${total} decided without a human`}
            />
            <Stat
              label="Escapes observed"
              value={live.escapes}
              tone={overCeiling ? "reject" : "default"}
              sub={
                stats?.escape_rate_observed != null
                  ? `${pct(stats.escape_rate_observed)} of defects vs ${pct(
                      policy.alpha_escape,
                    )} ceiling`
                  : "defects auto-passed"
              }
              title="Auto-passed units whose ground truth is defective. On a real line this number is unknowable in real time — it is visible here only because we are replaying labelled data."
            />
            <Stat label="Auto-pass" value={live.totals.auto_pass} tone="pass" />
            <Stat
              label="Awaiting review"
              value={stats?.pending_review ?? live.totals.defer}
              tone="defer"
              sub={`${live.totals.defer} deferred, ${stats?.reviewed ?? 0} cleared`}
            />
            <Stat label="Auto-reject" value={live.totals.auto_reject} tone="reject" />
          </div>

          {overCeiling && (stats?.total ?? 0) > 100 && (
            <Callout tone="danger">
              Observed escape rate {pct(stats!.escape_rate_observed)} exceeds the certified
              ceiling {pct(policy.alpha_escape)}. Either the held-out distribution differs
              from calibration, or this run is still small enough for the estimate to be
              noisy — check Audit &amp; Drift before concluding the gate is unsafe.
            </Callout>
          )}

          <Panel
            title="Arriving units"
            subtitle="Newest first. The bar under each thumbnail is the automated decision; a red pip marks a unit that is genuinely defective."
          >
            {live.units.length === 0 ? (
              <p className="py-10 text-center text-sm text-steel-muted">
                {live.connected ? "Waiting for the first unit…" : "Connecting…"}
              </p>
            ) : (
              <div className="-mx-1 flex gap-2 overflow-x-auto px-1 pb-2">
                {live.units.map((u) => {
                  const meta = DECISION_META[u.decision!];
                  const wrong =
                    (u.decision === "auto_pass" && u.true_label === 1) ||
                    (u.decision === "auto_reject" && u.true_label === 0);
                  return (
                    <div
                      key={u.unit_id}
                      className={`animate-unit-in relative shrink-0 overflow-hidden rounded-md border-2
                                  bg-stage transition-shadow hover:shadow-lift ${
                                    wrong ? "border-reject-dot" : meta.border
                                  }`}
                      title={`#${u.sequence} · score ${u.score?.toFixed(3)} · ${meta.label}${
                        wrong ? " · WRONG" : ""
                      }`}
                    >
                      <img
                        src={u.image_url}
                        alt=""
                        className="h-20 w-20 object-cover"
                        loading="lazy"
                      />
                      <div className={`absolute inset-x-0 bottom-0 h-1 ${meta.bar}`} />
                      {u.true_label === 1 && (
                        <div className="absolute right-1 top-1 h-2 w-2 rounded-full bg-reject-dot ring-2 ring-white/90" />
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </Panel>
        </>
      )}
    </div>
  );
}

function Field({
  label,
  value,
  onChange,
  min,
  max,
  step,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
}) {
  return (
    <div>
      <div className="label mb-2">{label}</div>
      <input
        type="number"
        className="input tnum font-mono"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}
