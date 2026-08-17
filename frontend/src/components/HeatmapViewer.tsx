import { useEffect, useState } from "react";

/**
 * Product image with the anomaly heatmap composited over it.
 *
 * **The stage stays dark inside a light UI.** This is the deliberate exception to the
 * theme, and it is a viewing decision rather than a stylistic one:
 *
 *  - The inferno ramp starts at near-black. On a white field its cool end vanishes into
 *    the surround, so a mostly-clean part reads as uniformly hot.
 *  - A white surround raises the perceived brightness and lowers the perceived contrast
 *    of the photograph inside it. Every tool built for judging images — Lightroom,
 *    Capture One, PACS viewers — puts a neutral dark field behind the frame for exactly
 *    this reason, whatever the rest of the interface does.
 *
 * Three viewing modes, because they answer different questions:
 *  - overlay: where is the model looking, in context. The default.
 *  - side-by-side: what does the part actually look like, undistracted.
 *  - blink: alternate the two. Small localised differences that the eye slides past in a
 *    static overlay pop out under alternation — the same trick astronomers use to find
 *    moving objects between plates.
 */
type Mode = "overlay" | "side" | "blink";

interface Props {
  imageUrl: string;
  heatmapUrl: string | null;
  /** Blind mode hides the heatmap entirely so the verdict stays independent of the model. */
  hidden?: boolean;
  className?: string;
}

export default function HeatmapViewer({
  imageUrl,
  heatmapUrl,
  hidden = false,
  className = "",
}: Props) {
  const [mode, setMode] = useState<Mode>("overlay");
  const [opacity, setOpacity] = useState(0.65);
  const [blinkOn, setBlinkOn] = useState(true);

  useEffect(() => {
    if (mode !== "blink" || hidden) return;
    const id = setInterval(() => setBlinkOn((b) => !b), 600);
    return () => clearInterval(id);
  }, [mode, hidden]);

  const showHeat = !hidden && heatmapUrl != null;

  return (
    <div className={`flex flex-col gap-2.5 ${className}`}>
      <div className="relative flex-1 overflow-hidden rounded-card border border-steel-line bg-stage shadow-stage">
        {mode === "side" && showHeat ? (
          <div className="grid h-full grid-cols-2 gap-px bg-stage-line">
            <img src={imageUrl} alt="unit" className="h-full w-full bg-stage object-contain" />
            <div className="relative bg-stage">
              <img src={imageUrl} alt="" className="h-full w-full object-contain" />
              <img
                src={heatmapUrl!}
                alt="anomaly heatmap"
                className="absolute inset-0 h-full w-full object-contain"
                style={{ opacity }}
              />
            </div>
          </div>
        ) : (
          <div className="relative h-full">
            <img src={imageUrl} alt="unit" className="h-full w-full object-contain" />
            {showHeat && (
              <img
                src={heatmapUrl!}
                alt="anomaly heatmap"
                className="absolute inset-0 h-full w-full object-contain transition-opacity duration-150"
                style={{ opacity: mode === "blink" ? (blinkOn ? opacity : 0) : opacity }}
              />
            )}
          </div>
        )}

        {hidden && (
          <div
            className="absolute right-2.5 top-2.5 rounded border border-white/15 bg-black/45
                       px-2 py-1 font-mono text-[10px] uppercase tracking-[0.1em]
                       text-white/80 backdrop-blur-sm"
          >
            blind
          </div>
        )}
      </div>

      {showHeat && (
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex overflow-hidden rounded-md border border-steel-line">
            {(["overlay", "side", "blink"] as Mode[]).map((m) => (
              <button
                key={m}
                onClick={() => setMode(m)}
                aria-pressed={mode === m}
                className={`px-2.5 py-1 text-[11px] font-medium capitalize transition ${
                  mode === m
                    ? "bg-azure-600 text-white"
                    : "bg-white text-steel-body hover:bg-steel-sunken hover:text-steel-ink"
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          <label className="flex min-w-[180px] flex-1 items-center gap-2.5 text-[11px] text-steel-muted">
            <span className="label">Overlay</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
              className="flex-1"
            />
            <span className="tnum w-9 text-right font-mono text-steel-body">
              {(opacity * 100).toFixed(0)}%
            </span>
          </label>
        </div>
      )}
    </div>
  );
}
