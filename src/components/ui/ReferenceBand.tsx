import type { ReferenceRange } from "@/engine";

interface Props {
  value: number;
  reference: ReferenceRange;
  format: (v: number) => string;
  /** What the reference is, for screen readers (e.g. "pro range"). */
  referenceName: string;
}

/**
 * A measured value against a reference distribution: the 10th-90th percentile as a band, the
 * median as a tick, the value as a marker. The scale is chosen so all of them fit, with margin.
 */
export function ReferenceBand({ value, reference, format, referenceName }: Props) {
  const lo0 = Math.min(reference.p10, value);
  const hi0 = Math.max(reference.p90, value);
  const pad = (hi0 - lo0) * 0.12 || Math.abs(hi0) * 0.1 || 1;
  const lo = lo0 - pad;
  const hi = hi0 + pad;
  const pos = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  const inside = value >= reference.p10 && value <= reference.p90;
  return (
    <div
      role="img"
      aria-label={`${format(value)}; ${referenceName} ${format(reference.p10)} to ${format(reference.p90)}, median ${format(
        reference.median,
      )}; ${inside ? "inside" : "outside"} the range`}
    >
      <div className="relative h-3">
        <div className="absolute inset-x-0 top-1/2 h-px bg-line" />
        <div
          className="absolute inset-y-0.5 rounded-[2px] bg-band"
          style={{ left: pos(reference.p10), width: `calc(${pos(reference.p90)} - ${pos(reference.p10)})` }}
        />
        <div className="absolute inset-y-0 w-px bg-muted" style={{ left: pos(reference.median) }} />
        <div className="absolute -inset-y-0.5 w-[3px] -translate-x-1/2 rounded-[1px] bg-ink" style={{ left: pos(value) }} />
      </div>
      <div className="num relative mt-0.5 h-4 text-[11px] text-faint" aria-hidden>
        <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: pos(reference.p10) }}>
          {format(reference.p10)}
        </span>
        <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: pos(reference.p90) }}>
          {format(reference.p90)}
        </span>
      </div>
    </div>
  );
}
