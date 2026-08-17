import { createContext, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";

/**
 * Selections that must survive navigation between screens: the object under inspection
 * and the run being watched. Kept in context rather than the URL because the review queue
 * and the monitor are two views of one ongoing shift, not independent deep-linkable pages.
 */
interface SessionState {
  objectName: string | null;
  setObjectName: (name: string | null) => void;
  runId: number | null;
  setRunId: (id: number | null) => void;
  /** Hides score and heatmap in the review queue. Persisted: it is a policy about how
   *  this operator's labels are collected, not a per-page toggle. */
  blindMode: boolean;
  setBlindMode: (on: boolean) => void;
}

const Ctx = createContext<SessionState | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [objectName, setObjectName] = useState<string | null>(
    () => localStorage.getItem("vi.object"),
  );
  const [runId, setRunId] = useState<number | null>(() => {
    const raw = localStorage.getItem("vi.runId");
    return raw ? Number(raw) : null;
  });
  const [blindMode, setBlindMode] = useState<boolean>(
    () => localStorage.getItem("vi.blind") === "1",
  );

  useEffect(() => {
    if (objectName) localStorage.setItem("vi.object", objectName);
  }, [objectName]);
  useEffect(() => {
    if (runId != null) localStorage.setItem("vi.runId", String(runId));
    else localStorage.removeItem("vi.runId");
  }, [runId]);
  useEffect(() => {
    localStorage.setItem("vi.blind", blindMode ? "1" : "0");
  }, [blindMode]);

  const value = useMemo(
    () => ({ objectName, setObjectName, runId, setRunId, blindMode, setBlindMode }),
    [objectName, runId, blindMode],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useSession(): SessionState {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useSession must be used inside SessionProvider");
  return ctx;
}
