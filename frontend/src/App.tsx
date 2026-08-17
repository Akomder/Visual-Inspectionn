import { useEffect } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";

import { api } from "./api/client";
import { SessionProvider, useSession } from "./state";

const NAV = [
  { to: "/monitor", label: "Line Monitor" },
  { to: "/queue", label: "Review Queue" },
  { to: "/policy", label: "Policy Studio" },
  { to: "/model", label: "Model & Eval" },
  { to: "/audit", label: "Audit & Drift" },
];

function ObjectPicker() {
  const { objectName, setObjectName } = useSession();
  const { data: objects } = useQuery({ queryKey: ["objects"], queryFn: api.objects });

  const scored = objects?.filter((o) => o.has_scores) ?? [];

  // Default to the first scored object so the app is never blank on first load.
  // In an effect, not during render -- setting state mid-render loops.
  useEffect(() => {
    if (scored.length && !objectName) setObjectName(scored[0].name);
  }, [scored, objectName, setObjectName]);

  return (
    <label className="flex items-center gap-2">
      <span className="label hidden sm:block">Object</span>
      <select
        className="input w-40"
        value={objectName ?? ""}
        onChange={(e) => setObjectName(e.target.value || null)}
      >
        {scored.length === 0 && <option value="">no scored objects</option>}
        {scored.map((o) => (
          <option key={o.name} value={o.name}>
            {o.name}
          </option>
        ))}
      </select>
    </label>
  );
}

function Shell() {
  const { data: health, isError } = useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: 30_000,
  });

  const online = !!health && !isError;

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-30 border-b border-steel-line bg-white/85 backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2 px-5 py-2.5">
          {/* Wordmark: the rule under "Visual" is the deferral band in miniature —
              pass / review / reject, the three states the whole product is about. */}
          <div className="flex items-center gap-2.5">
            <span aria-hidden className="flex h-7 w-[3px] flex-col overflow-hidden rounded-full">
              <span className="flex-1 bg-pass-dot" />
              <span className="flex-1 bg-defer-dot" />
              <span className="flex-1 bg-reject-dot" />
            </span>
            <span className="flex flex-col leading-none">
              <span className="text-[13px] font-semibold tracking-tight text-steel-ink">
                Visual Inspection
              </span>
              <span className="mt-0.5 text-[10px] uppercase tracking-[0.11em] text-steel-muted">
                Selective automation
              </span>
            </span>
          </div>

          <nav className="flex items-center gap-0.5">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  `relative rounded-md px-2.5 py-1.5 text-[13px] font-medium transition ${
                    isActive
                      ? "bg-azure-50 text-azure-700"
                      : "text-steel-body hover:bg-steel-sunken hover:text-steel-ink"
                  }`
                }
              >
                {({ isActive }) => (
                  <>
                    {item.label}
                    {isActive && (
                      <span className="absolute inset-x-2.5 -bottom-[9px] h-[2px] rounded-full bg-azure-500" />
                    )}
                  </>
                )}
              </NavLink>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-3">
            <ObjectPicker />
            <span
              className="flex items-center gap-1.5 rounded-md border border-steel-line
                         bg-steel-sunken px-2 py-1 font-mono text-[10px] uppercase
                         tracking-wide text-steel-body"
              title={
                online
                  ? `Backend reachable — scoring on ${health.device}`
                  : "Backend unreachable"
              }
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  online ? "bg-pass-dot" : "bg-reject-dot"
                }`}
              />
              {online ? health.device : "offline"}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1600px] flex-1 px-5 py-5">
        <Outlet />
      </main>
    </div>
  );
}

export default function App() {
  return (
    <SessionProvider>
      <Shell />
    </SessionProvider>
  );
}
