import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api } from "../api/client";
import type { PolicyRecord, UnitRecord } from "../api/types";
import HeatmapViewer from "../components/HeatmapViewer";
import ScoreBand from "../components/ScoreBand";
import { Callout, Empty, Panel, Row, pct } from "../components/primitives";
import { useSession } from "../state";

type Sort = "score_desc" | "score_asc" | "arrival";

/**
 * Adjudication of deferred units.
 *
 * Design priorities, in order:
 *  1. Speed. A reviewer works this screen for hours; every extra interaction is multiplied
 *     by thousands. Hence keyboard-first with no mouse required, and prefetched images so
 *     the next unit is already decoded when the current verdict lands.
 *  2. Recoverability. `U` undoes the last verdict. Without undo, reviewers slow down to
 *     avoid mistakes, which costs more than the mistakes would.
 *  3. Label integrity. Blind mode hides score and heatmap. Verdicts made while looking at
 *     the model's opinion are partly echoes of it, and only blinded ones are eligible to
 *     re-enter the calibration set.
 *
 * The layout gives the image the largest uninterrupted rectangle on the page and keeps all
 * chrome out of its way; everything numeric lives in the right rail.
 */
export default function ReviewQueue() {
  const { objectName, blindMode, setBlindMode } = useSession();
  const qc = useQueryClient();
  const [sort, setSort] = useState<Sort>("score_desc");
  const [cursor, setCursor] = useState(0);
  const [lastReviewed, setLastReviewed] = useState<number | null>(null);
  const shownAt = useRef<number>(Date.now());

  const { data: queue = [], isLoading } = useQuery({
    queryKey: ["queue", objectName, sort],
    queryFn: () => api.queue({ object_name: objectName ?? undefined, sort, limit: 200 }),
    enabled: !!objectName,
    refetchInterval: 5_000,
  });

  const { data: policies = [] } = useQuery({
    queryKey: ["policies", objectName, "active"],
    queryFn: () => api.policies(objectName ?? undefined, true),
    enabled: !!objectName,
  });
  const policy: PolicyRecord | undefined = policies[0];

  const current: UnitRecord | undefined = queue[cursor];
  const next: UnitRecord | undefined = queue[cursor + 1];

  useEffect(() => {
    if (cursor >= queue.length) setCursor(Math.max(0, queue.length - 1));
  }, [queue.length, cursor]);

  useEffect(() => {
    shownAt.current = Date.now();
  }, [current?.id]);

  // Decode the next image while the reviewer looks at this one, so the hand-off is instant.
  useEffect(() => {
    if (!next) return;
    const img = new Image();
    img.src = next.image_url;
    if (next.heatmap_url && !blindMode) {
      const h = new Image();
      h.src = next.heatmap_url;
    }
  }, [next, blindMode]);

  const submit = useMutation({
    mutationFn: ({ unit, verdict }: { unit: UnitRecord; verdict: number }) =>
      api.review(unit.id, {
        verdict,
        blinded: blindMode,
        duration_ms: Date.now() - shownAt.current,
      }),
    onSuccess: (_data, vars) => {
      setLastReviewed(vars.unit.id);
      qc.invalidateQueries({ queryKey: ["queue"] });
      qc.invalidateQueries({ queryKey: ["runStats"] });
    },
  });

  const undo = useMutation({
    mutationFn: (unitId: number) => api.undoReview(unitId),
    onSuccess: () => {
      setLastReviewed(null);
      qc.invalidateQueries({ queryKey: ["queue"] });
    },
  });

  const decide = useCallback(
    (verdict: number) => {
      if (!current || submit.isPending) return;
      submit.mutate({ unit: current, verdict });
    },
    [current, submit],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      switch (e.key.toLowerCase()) {
        case "j":
          e.preventDefault();
          decide(0);
          break;
        case "f":
          e.preventDefault();
          decide(1);
          break;
        case "u":
          e.preventDefault();
          if (lastReviewed != null) undo.mutate(lastReviewed);
          break;
        case "arrowright":
          setCursor((c) => Math.min(c + 1, queue.length - 1));
          break;
        case "arrowleft":
          setCursor((c) => Math.max(c - 1, 0));
          break;
        case "b":
          setBlindMode(!blindMode);
          break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [decide, queue.length, lastReviewed, undo, blindMode, setBlindMode]);

  const scoreRange = useMemo(() => {
    if (!queue.length) return null;
    const scores = queue.map((u) => u.score);
    return { min: Math.min(...scores), max: Math.max(...scores) };
  }, [queue]);

  if (!objectName) return <Empty>Select an object to begin reviewing.</Empty>;
  if (isLoading) return <Empty>Loading queue...</Empty>;

  if (!queue.length) {
    return (
      <Empty>
        <p className="mb-2 text-base font-semibold text-steel-ink">Queue clear</p>
        <p>
          No deferred units awaiting review for{" "}
          <span className="font-mono text-steel-ink">{objectName}</span>. Start a run from
          the Line Monitor to feed the queue.
        </p>
      </Empty>
    );
  }

  const progress = queue.length ? cursor / queue.length : 0;

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
      <div className="flex min-w-0 flex-col gap-3">
        <div className="card flex flex-wrap items-center gap-x-4 gap-y-2.5 px-4 py-2.5">
          <div className="flex items-baseline gap-2">
            <span className="tnum text-xl font-semibold leading-none text-steel-ink">
              {cursor + 1}
            </span>
            <span className="text-[12px] text-steel-muted">of {queue.length} pending</span>
          </div>

          <div className="hidden h-1 w-24 overflow-hidden rounded-full bg-steel-line sm:block">
            <div
              className="h-full rounded-full bg-azure-500 transition-all"
              style={{ width: `${progress * 100}%` }}
            />
          </div>

          <select
            className="input w-auto"
            value={sort}
            onChange={(e) => {
              setSort(e.target.value as Sort);
              setCursor(0);
            }}
            title="Score-descending means an unfinished shift leaves the least suspicious units unreviewed."
          >
            <option value="score_desc">Most suspicious first</option>
            <option value="score_asc">Least suspicious first</option>
            <option value="arrival">Arrival order</option>
          </select>

          <label
            className={`flex cursor-pointer items-center gap-2 rounded-md border px-2 py-1
                        text-[12px] font-medium transition ${
                          blindMode
                            ? "border-azure-300 bg-azure-50 text-azure-700"
                            : "border-steel-line bg-white text-steel-body hover:bg-steel-sunken"
                        }`}
          >
            <input
              type="checkbox"
              checked={blindMode}
              onChange={(e) => setBlindMode(e.target.checked)}
              className="h-3.5 w-3.5 accent-azure-500"
            />
            Blind mode
            <span className="kbd">B</span>
          </label>

          <div className="ml-auto hidden items-center gap-1.5 text-[11px] text-steel-muted lg:flex">
            <span className="kbd">J</span> pass
            <span className="kbd ml-2">F</span> defect
            <span className="kbd ml-2">U</span> undo
            <span className="kbd ml-2">&larr;&rarr;</span> browse
          </div>
        </div>

        {current && (
          <>
            <HeatmapViewer
              imageUrl={current.image_url}
              heatmapUrl={current.heatmap_url}
              hidden={blindMode}
              className="h-[min(58vh,540px)]"
            />

            <div className="flex gap-2.5">
              <button
                onClick={() => decide(0)}
                disabled={submit.isPending}
                className="btn flex-1 border-pass-line bg-pass-bg py-3 text-[15px] text-pass-text
                           hover:border-pass-dot hover:bg-pass-bg hover:text-pass-text"
              >
                Pass <span className="kbd ml-1.5">J</span>
              </button>
              <button
                onClick={() => decide(1)}
                disabled={submit.isPending}
                className="btn flex-1 border-reject-line bg-reject-bg py-3 text-[15px] text-reject-text
                           hover:border-reject-dot hover:bg-reject-bg hover:text-reject-text"
              >
                Defect <span className="kbd ml-1.5">F</span>
              </button>
              <button
                onClick={() => lastReviewed != null && undo.mutate(lastReviewed)}
                disabled={lastReviewed == null || undo.isPending}
                className="btn px-5"
              >
                Undo <span className="kbd ml-1.5">U</span>
              </button>
            </div>
          </>
        )}
      </div>

      <div className="flex flex-col gap-3">
        <Panel title="This unit">
          {current && (
            <dl className="text-[12px]">
              <Row
                label="ID"
                value={<span className="font-mono text-[11px]">{current.uid}</span>}
              />
              <Row label="Sequence" value={`#${current.sequence}`} />
              <Row
                label="Score"
                value={
                  blindMode ? (
                    <span className="font-normal text-steel-muted">hidden</span>
                  ) : (
                    <span className="font-mono">{current.score.toFixed(4)}</span>
                  )
                }
              />
            </dl>
          )}

          {current && policy && !blindMode && (
            <div className="mt-3.5">
              <ScoreBand
                score={current.score}
                tLo={policy.t_lo}
                tHi={policy.t_hi}
                min={scoreRange?.min}
                max={scoreRange?.max}
              />
            </div>
          )}

          {blindMode && (
            <div className="mt-3.5">
              <Callout tone="info">
                Score and heatmap hidden. Verdicts recorded in blind mode are independent of
                the model, so they are the only ones eligible to re-enter the calibration set.
              </Callout>
            </div>
          )}
        </Panel>

        {policy && (
          <Panel
            title="Active policy"
            subtitle={`Committed ${new Date(policy.created_at).toLocaleString()}`}
          >
            <dl className="text-[12px]">
              <Row
                label="Auto-pass below"
                value={<span className="font-mono text-pass-text">{policy.t_lo.toFixed(4)}</span>}
              />
              <Row
                label="Auto-reject above"
                value={
                  <span className="font-mono text-reject-text">{policy.t_hi.toFixed(4)}</span>
                }
              />
              <Row
                label="Escape ceiling"
                value={pct(policy.alpha_escape)}
                hint={`certified ${pct(policy.escape_upper_bound)} from ${policy.n_cal_defect} calibration defects`}
              />
              <Row label="Scrap ceiling" value={pct(policy.beta_scrap)} />
              <Row label="Projected automation" value={pct(policy.projected_automation_rate)} />
            </dl>
            {!policy.feasible && (
              <div className="mt-3">
                <Callout tone="danger">
                  This policy is not certifiable at the requested ceilings &mdash; the
                  calibration set is too small. Units are still being routed, but the stated
                  guarantee is not supported by the evidence.
                </Callout>
              </div>
            )}
          </Panel>
        )}

        {!policy && (
          <Callout tone="warn">
            No active policy for {objectName}. Commit one in Policy Studio &mdash; without it
            there is no band to place this unit in.
          </Callout>
        )}
      </div>
    </div>
  );
}
