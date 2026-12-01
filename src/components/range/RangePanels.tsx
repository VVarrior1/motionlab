import type { Movement, RangeSummary, SessionRep, Side, SideSummary } from "@/engine";

const SIDE_LABEL: Record<Side, string> = { left: "Left", right: "Right" };
const deg = (v: number) => `${Math.round(v)}°`;
const secs = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

/** Top of the scale every range bar shares: the normal maximum, or a larger measured peak. */
export function scaleMax(movement: Movement, reps: readonly SessionRep[]): number {
  return Math.max(movement.normal.max, ...reps.map((r) => r.peak)) * 1.05;
}

interface RepCountsProps {
  counts: Record<Side, number>;
  angles: Record<Side, number | null>;
  /** At the end of a clip: sides with a rep still under way, which is not counted. */
  unfinished: Record<Side, boolean> | null;
}

export function RepCounts({ counts, angles, unfinished }: RepCountsProps) {
  return (
    <div className="grid grid-cols-2 gap-4">
      {(["left", "right"] as const).map((side) => (
        <div key={side}>
          <p className="text-[13px] text-muted">{SIDE_LABEL[side]} reps</p>
          <p className="num text-[56px] leading-none font-medium [font-stretch:118%]" data-reps={side}>
            {counts[side]}
          </p>
          {unfinished ? (
            <p className="mt-1 text-[13px] text-faint">
              {unfinished[side] ? "+1 unfinished: the clip ended mid-rep" : "no rep under way at the end"}
            </p>
          ) : (
            <p className="num mt-1 text-[13px] text-faint">
              now <span className="text-ink">{angles[side] === null ? "not visible" : deg(angles[side])}</span>
            </p>
          )}
        </div>
      ))}
    </div>
  );
}

function SideRange({ side, s, movement, max }: { side: Side; s: SideSummary; movement: Movement; max: number }) {
  const pos = (v: number) => `${(Math.max(0, v) / max) * 100}%`;
  return (
    <div>
      <div className="flex items-baseline justify-between text-[13px]">
        <span className="text-muted">{SIDE_LABEL[side]}</span>
        <span className="num">
          best <span className="text-ink">{deg(s.bestPeak)}</span>
          <span className="ml-3 text-muted">mean {deg(s.meanPeak)}</span>
        </span>
      </div>
      <div
        className="relative mt-1.5 h-3"
        role="img"
        aria-label={`${SIDE_LABEL[side]}: best ${deg(s.bestPeak)}, mean ${deg(s.meanPeak)}, normal up to ${deg(movement.normal.max)}`}
      >
        <div className="absolute inset-x-0 top-1/2 h-px bg-line" />
        <div className="absolute inset-y-0.5 rounded-[2px] bg-band" style={{ left: pos(movement.normal.min), width: `calc(${pos(movement.normal.max)} - ${pos(movement.normal.min)})` }} />
        <div className="absolute inset-y-0 w-px bg-muted" style={{ left: pos(s.meanPeak) }} />
        <div className="absolute -inset-y-0.5 w-[3px] -translate-x-1/2 rounded-[1px] bg-ink" style={{ left: pos(s.bestPeak) }} />
      </div>
    </div>
  );
}

export function RangeSummaryPanel({ summary, movement, max }: { summary: RangeSummary; movement: Movement; max: number }) {
  const sides = (["left", "right"] as const).filter((side) => summary.perSide[side]);
  return (
    <div className="space-y-4">
      <div className="space-y-3">
        {sides.map((side) => (
          <SideRange key={side} side={side} s={summary.perSide[side]!} movement={movement} max={max} />
        ))}
        <p className="text-[12px] text-faint">
          Band: normal adult range {deg(movement.normal.min)} to {deg(movement.normal.max)} (AAOS). Marker: best rep. Tick: mean.
        </p>
      </div>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 text-[13px]">
        <div>
          <dt className="text-muted">Symmetry</dt>
          <dd className="num text-[18px]">{summary.symmetryPct === null ? "needs both sides" : `${Math.round(summary.symmetryPct)}%`}</dd>
        </div>
        {sides.map((side) => {
          const s = summary.perSide[side]!;
          return (
            <div key={side}>
              <dt className="text-muted">{SIDE_LABEL[side]} tempo, up / down</dt>
              <dd className="num text-[18px]">
                {secs(s.meanUpMs)} / {secs(s.meanDownMs)}
              </dd>
              <dd className="num text-[12px] text-faint">peak spread ± {s.peakSd.toFixed(1)}°</dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}

/** One row per rep number, left and right bars side by side. */
export function RepBars({ reps, max }: { reps: readonly SessionRep[]; max: number }) {
  const count = Math.max(0, ...reps.map((r) => r.index));
  const find = (side: Side, index: number) => reps.find((r) => r.side === side && r.index === index);
  if (count === 0) return <p className="text-[13px] text-faint">Reps appear here as they are completed.</p>;
  return (
    <table className="w-full text-[13px]">
      <caption className="sr-only">Peak angle of each rep, left and right</caption>
      <thead>
        <tr className="text-left text-faint">
          <th className="w-8 pb-1 font-normal">Rep</th>
          <th className="pb-1 font-normal">Left</th>
          <th className="pb-1 pl-3 font-normal">Right</th>
        </tr>
      </thead>
      <tbody>
        {Array.from({ length: count }, (_, i) => i + 1).map((index) => (
          <tr key={index}>
            <td className="num py-1 text-faint">{index}</td>
            {(["left", "right"] as const).map((side) => {
              const r = find(side, index);
              return (
                <td key={side} className={`py-1 ${side === "right" ? "pl-3" : ""}`}>
                  {r ? (
                    <div className="flex items-center gap-2">
                      <div className="h-2 flex-1 rounded-[1px] bg-line">
                        <div className={`h-full rounded-[1px] ${side === "left" ? "bg-ink" : "bg-muted"}`} style={{ width: `${(r.peak / max) * 100}%` }} />
                      </div>
                      <span className="num w-10 text-right">{deg(r.peak)}</span>
                      {r.flags.length > 0 && (
                        <span className="text-warn" title={r.flags.map((f) => f.message).join(" ")}>
                          lean
                        </span>
                      )}
                    </div>
                  ) : (
                    <span className="text-faint">–</span>
                  )}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function CompensationFlags({ reps }: { reps: readonly SessionRep[] }) {
  const flagged = reps.filter((r) => r.flags.length > 0);
  if (flagged.length === 0) return null;
  return (
    <ul className="space-y-2" aria-label="Compensation flags">
      {flagged.map((r) => (
        <li key={`${r.side}-${r.index}`} className="border-l-2 border-warn pl-3 text-[13px] text-muted">
          <span className="text-ink">
            {SIDE_LABEL[r.side]} rep {r.index}:
          </span>{" "}
          {r.flags.map((f) => f.message).join(" ")}
        </li>
      ))}
    </ul>
  );
}
