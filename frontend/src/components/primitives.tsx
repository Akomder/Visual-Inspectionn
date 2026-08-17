import type { ReactNode } from "react";
import type { Decision } from "../api/types";

/**
 * Decision semantics.
 *
 * Each carries a `label` as well as a colour: a verdict must never be conveyable by hue
 * alone. Roughly 8% of men have a red/green deficiency, and this screen's two most
 * consequential states are exactly red and green.
 */
export const DECISION_META: Record<
  Decision,
  { label: string; text: string; bg: string; border: string; dot: string; bar: string }
> = {
  auto_pass: {
    label: "Auto-pass",
    text: "text-pass-text",
    bg: "bg-pass-bg",
    border: "border-pass-line",
    dot: "bg-pass-dot",
    bar: "bg-pass-dot",
  },
  defer: {
    label: "Review",
    text: "text-defer-text",
    bg: "bg-defer-bg",
    border: "border-defer-line",
    dot: "bg-defer-dot",
    bar: "bg-defer-dot",
  },
  auto_reject: {
    label: "Auto-reject",
    text: "text-reject-text",
    bg: "bg-reject-bg",
    border: "border-reject-line",
    dot: "bg-reject-dot",
    bar: "bg-reject-dot",
  },
};

export function DecisionBadge({ decision }: { decision: Decision }) {
  const m = DECISION_META[decision];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px]
                  font-medium ${m.bg} ${m.border} ${m.text}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${m.dot}`} />
      {m.label}
    </span>
  );
}

const TONE_TEXT = {
  default: "text-steel-ink",
  azure: "text-azure-600",
  pass: "text-pass-text",
  defer: "text-defer-text",
  reject: "text-reject-text",
} as const;

const TONE_RAIL = {
  default: "bg-steel-line-strong",
  azure: "bg-azure-500",
  pass: "bg-pass-dot",
  defer: "bg-defer-dot",
  reject: "bg-reject-dot",
} as const;

/**
 * A single readout.
 *
 * The coloured rail on the left edge is the one piece of ornament here, and it earns its
 * place: it lets a supervisor find the escape counter in a row of five tiles by position
 * and colour before reading any text.
 */
export function Stat({
  label,
  value,
  sub,
  tone = "default",
  title,
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  tone?: keyof typeof TONE_TEXT;
  title?: string;
}) {
  return (
    <div className="card relative overflow-hidden px-3.5 py-3 pl-4" title={title}>
      <span className={`absolute inset-y-0 left-0 w-[3px] ${TONE_RAIL[tone]}`} />
      <div className="label">{label}</div>
      <div className={`tnum mt-1.5 text-2xl font-semibold leading-none ${TONE_TEXT[tone]}`}>
        {value}
      </div>
      {sub != null && (
        <div className="mt-1.5 text-[11px] leading-snug text-steel-muted">{sub}</div>
      )}
    </div>
  );
}

export function Panel({
  title,
  subtitle,
  right,
  children,
  className = "",
  bodyClassName = "p-4",
}: {
  title?: string;
  subtitle?: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <header className="flex items-start justify-between gap-4 border-b border-steel-line px-4 py-3">
          <div className="min-w-0">
            {title && (
              <h2 className="text-[13px] font-semibold tracking-tight text-steel-ink">
                {title}
              </h2>
            )}
            {subtitle && (
              <p className="mt-1 max-w-prose text-[11px] leading-relaxed text-steel-muted">
                {subtitle}
              </p>
            )}
          </div>
          {right && <div className="shrink-0">{right}</div>}
        </header>
      )}
      <div className={bodyClassName}>{children}</div>
    </section>
  );
}

export function Callout({
  tone = "info",
  children,
}: {
  tone?: "info" | "warn" | "danger";
  children: ReactNode;
}) {
  const cls = {
    info: "border-azure-200 bg-azure-50 text-azure-700",
    warn: "border-defer-line bg-defer-bg text-defer-text",
    danger: "border-reject-line bg-reject-bg text-reject-text",
  }[tone];
  return (
    <div
      className={`flex gap-2.5 rounded-md border px-3.5 py-2.5 text-[12px] leading-relaxed ${cls}`}
    >
      <span aria-hidden className="mt-[3px] block h-1.5 w-1.5 shrink-0 rounded-full bg-current opacity-70" />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div
      className="flex min-h-[260px] items-center justify-center rounded-card border border-dashed
                 border-steel-line-strong bg-white/60 px-6 text-center text-sm text-steel-body"
    >
      <div className="max-w-md leading-relaxed">{children}</div>
    </div>
  );
}

/** Key/value row used inside panels. */
export function Row({
  label,
  value,
  hint,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
}) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-steel-line/60 py-1.5 last:border-0">
      <dt className="text-steel-body">{label}</dt>
      <dd className="tnum text-right font-medium text-steel-ink">
        {value}
        {hint && <div className="text-[10px] font-normal text-steel-muted">{hint}</div>}
      </dd>
    </div>
  );
}

export const pct = (x: number | null | undefined, digits = 1) =>
  x == null || Number.isNaN(x) ? "—" : `${(x * 100).toFixed(digits)}%`;

export const num = (x: number | null | undefined, digits = 3) =>
  x == null || Number.isNaN(x) ? "—" : x.toFixed(digits);

/** Shared Recharts styling, so all four charts read as one instrument. */
export const CHART = {
  grid: "#D6E3EE",
  tick: { fill: "#7C93A6", fontSize: 11 },
  axisLabel: { fill: "#7C93A6", fontSize: 11 },
  series: "#1E8BDE",
  bound: "#E8930C",
  ceiling: "#C0271F",
  normal: "#0EA97B",
  defect: "#E03A30",
  tooltip: {
    background: "#FFFFFF",
    border: "1px solid #D6E3EE",
    borderRadius: 8,
    fontSize: 12,
    boxShadow: "0 8px 20px -6px rgba(11,34,51,0.14)",
    color: "#0B2233",
  } as const,
};
