import { useEffect, useRef, useState } from "react";
import type { Decision, UnitEvent } from "../api/types";

export interface LiveState {
  connected: boolean;
  units: UnitEvent[];
  totals: Record<Decision, number>;
  escapes: number;
  finished: boolean;
}

const EMPTY_TOTALS: Record<Decision, number> = {
  auto_pass: 0,
  auto_reject: 0,
  defer: 0,
};

/**
 * Live unit stream for one run.
 *
 * Retains only the most recent `keep` units: the Line Monitor is a live view, and an
 * unbounded array would grow without limit across a long shift while nothing on screen can
 * show more than a screenful. History lives in the database, not in this hook.
 *
 * Reconnects with exponential backoff so a brief network blip does not silently leave the
 * monitor frozen on stale numbers — the worst failure mode for a screen someone is
 * watching to decide whether the line is healthy.
 */
export function useRunSocket(runId: number | null, keep = 120): LiveState {
  const [connected, setConnected] = useState(false);
  const [units, setUnits] = useState<UnitEvent[]>([]);
  const [totals, setTotals] = useState<Record<Decision, number>>(EMPTY_TOTALS);
  const [escapes, setEscapes] = useState(0);
  const [finished, setFinished] = useState(false);
  const retry = useRef(0);

  useEffect(() => {
    if (runId == null) {
      setConnected(false);
      return;
    }

    setUnits([]);
    setTotals(EMPTY_TOTALS);
    setEscapes(0);
    setFinished(false);

    let socket: WebSocket | null = null;
    let timer: number | undefined;
    let cancelled = false;

    const connect = () => {
      if (cancelled) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${proto}://${window.location.host}/ws/runs/${runId}`);

      socket.onopen = () => {
        retry.current = 0;
        setConnected(true);
      };

      socket.onmessage = (ev) => {
        const event: UnitEvent = JSON.parse(ev.data);
        if (event.type === "heartbeat") return;

        if (event.type === "unit") {
          setUnits((prev) => [event, ...prev].slice(0, keep));
          if (event.totals) setTotals(event.totals);
          if (event.escapes_observed != null) setEscapes(event.escapes_observed);
        } else {
          setFinished(true);
          if (event.totals) setTotals(event.totals);
        }
      };

      socket.onclose = () => {
        setConnected(false);
        if (cancelled) return;
        const delay = Math.min(1000 * 2 ** retry.current++, 15_000);
        timer = window.setTimeout(connect, delay);
      };

      socket.onerror = () => socket?.close();
    };

    connect();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
      socket?.close();
    };
  }, [runId, keep]);

  return { connected, units, totals, escapes, finished };
}
