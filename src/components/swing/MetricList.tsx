import { formatMetricValue, REFERENCE_SOURCE, type SwingMetric } from "@/engine";
import { ReferenceBand } from "@/components/ui/ReferenceBand";

/** Visibility below this makes a value unreliable enough to say so next to it. */
const LOW_VISIBILITY = 0.6;
const GOOD_VISIBILITY = 0.8;

function VisibilityMeter({ value }: { value: number }) {
  const level = value >= GOOD_VISIBILITY ? 3 : value >= LOW_VISIBILITY ? 2 : 1;
  const words = ["", "low", "fair", "good"][level];
  return (
    <span className="inline-flex items-end gap-[2px]" title={`Landmark visibility ${value.toFixed(2)} (${words})`}>
      {[1, 2, 3].map((k) => (
        <span key={k} className={`w-[3px] rounded-[1px] ${k <= level ? "bg-muted" : "bg-line"}`} style={{ height: 4 + k * 3 }} />
      ))}
      <span className="sr-only">Landmark visibility {words}</span>
    </span>
  );
}

function MetricRow({ m }: { m: SwingMetric }) {
  const low = m.confidence < LOW_VISIBILITY;
  const fmt = (v: number) => formatMetricValue({ value: v, unit: m.unit });
  return (
    <li className="border-t border-line py-3 first:border-t-0">
      <div className="flex items-baseline gap-3">
        <span className={`min-w-0 flex-1 text-[14px] ${low ? "text-muted" : ""}`}>
          {m.label}
          {m.estimate && (
            <span className="ml-1.5 text-[12px] text-faint" title="From monocular 3D landmarks: approximate, best for comparing your own swings">
              estimate
            </span>
          )}
        </span>
        <VisibilityMeter value={m.confidence} />
        <span className={`num w-16 text-right text-[17px] ${low ? "text-muted" : ""}`}>{fmt(m.value)}</span>
      </div>
      {m.reference && (
        <div className="mt-2">
          <ReferenceBand value={m.value} reference={m.reference} format={fmt} referenceName="pro range" />
        </div>
      )}
      {low && <p className="mt-1 text-[12px] text-warn">Low landmark visibility: treat this value with caution.</p>}
      <details className="group mt-1">
        <summary className="cursor-pointer list-none text-[12px] text-faint hover:text-muted">
          <span className="group-open:hidden">How it is measured</span>
          <span className="hidden group-open:inline">Hide</span>
        </summary>
        <p className="mt-1 text-[13px] text-muted">{m.how}</p>
      </details>
    </li>
  );
}

interface Props {
  metrics: SwingMetric[];
  viewLabel: string;
}

/** Body positions at the key frames, each against the pro range for the same camera view. */
export function MetricList({ metrics, viewLabel }: Props) {
  return (
    <section aria-labelledby="positions-title" className="rounded-md border border-line bg-panel p-4 sm:p-5">
      <h2 id="positions-title" className="text-[14px] text-muted">
        Positions, {viewLabel.toLowerCase()} view
      </h2>
      {metrics.length === 0 ? (
        <p className="mt-3 text-[14px] text-muted">
          No position metrics: the pose was missing at address, top or impact, or the camera view could not be told.
        </p>
      ) : (
        <ul className="mt-1">
          {metrics.map((m) => (
            <MetricRow key={m.id} m={m} />
          ))}
        </ul>
      )}
      <details className="mt-3 border-t border-line pt-3">
        <summary className="cursor-pointer text-[12px] text-faint hover:text-muted">About the pro ranges</summary>
        <p className="mt-1 text-[13px] text-muted">
          {REFERENCE_SOURCE} Bands show the 10th to 90th percentile, the tick the median. Ranges are kept per camera view
          because a single camera sees rotations differently from the front and from behind.
        </p>
      </details>
    </section>
  );
}
