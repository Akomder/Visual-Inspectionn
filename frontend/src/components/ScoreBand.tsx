/**
 * Where a unit's score sits relative to the two thresholds.
 *
 * This is context the inspector cannot get from the image. A deferred unit sitting just
 * below the auto-reject line is a very different proposition from one sitting just above
 * auto-pass, and knowing which changes how hard you look. The band renders the three
 * decision regions to scale, so "barely deferred" and "almost scrapped" are visually
 * distinct rather than both being "in the middle".
 *
 * Drawn as a machined gauge: tinted regions, hairline threshold rules, and a single dark
 * needle. The needle is near-black rather than coloured, so it stays legible wherever it
 * lands across three differently-tinted zones.
 */
interface Props {
  score: number;
  tLo: number;
  tHi: number;
  /** Score range to draw across. Defaults to a margin either side of the band. */
  min?: number;
  max?: number;
  showValue?: boolean;
  height?: number;
}

export default function ScoreBand({
  score,
  tLo,
  tHi,
  min,
  max,
  showValue = true,
  height = 34,
}: Props) {
  const span = Math.max(tHi - tLo, 1e-9);
  const lo = min ?? Math.min(score, tLo - span * 0.8);
  const hi = max ?? Math.max(score, tHi + span * 0.8);
  const range = Math.max(hi - lo, 1e-9);

  const at = (v: number) => `${(((v - lo) / range) * 100).toFixed(2)}%`;
  const inBand = score >= tLo && score <= tHi;
  const positionInBand = inBand ? (score - tLo) / span : null;

  return (
    <div className="w-full">
      <div
        className="relative w-full overflow-hidden rounded-md border border-steel-line bg-steel-sunken"
        style={{ height }}
      >
        <div
          className="absolute inset-y-0 left-0 bg-pass-bg"
          style={{ width: at(tLo) }}
          title="auto-pass"
        />
        <div
          className="absolute inset-y-0 bg-defer-bg"
          style={{ left: at(tLo), width: `${(((tHi - tLo) / range) * 100).toFixed(2)}%` }}
          title="human review"
        />
        <div
          className="absolute inset-y-0 right-0 bg-reject-bg"
          style={{ left: at(tHi) }}
          title="auto-reject"
        />

        <div className="absolute inset-y-0 w-px bg-pass-line" style={{ left: at(tLo) }} />
        <div className="absolute inset-y-0 w-px bg-reject-line" style={{ left: at(tHi) }} />

        {/* Needle, with a soft halo so it reads against any of the three tints. */}
        <div
          className="absolute inset-y-0 w-[2px] -translate-x-px rounded-full bg-steel-ink"
          style={{ left: at(score), boxShadow: "0 0 0 2px rgba(255,255,255,0.75)" }}
        />
      </div>

      <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-steel-muted">
        <span className="text-pass-text">pass &lt; {tLo.toFixed(2)}</span>
        {showValue && (
          <span className="tnum font-medium text-steel-ink">
            {score.toFixed(3)}
            {positionInBand != null && (
              <span className="ml-1.5 font-normal text-steel-muted">
                {(positionInBand * 100).toFixed(0)}% into band
              </span>
            )}
          </span>
        )}
        <span className="text-reject-text">{tHi.toFixed(2)} &lt; reject</span>
      </div>
    </div>
  );
}
