import type { SwingMetric, Tempo } from "@/engine";
import { ReferenceBand } from "@/components/ui/ReferenceBand";

interface Props {
  tempo: Tempo;
  /** The engine's tempo_ratio metric, which carries the reference range for the detected view. */
  ratioMetric: SwingMetric | undefined;
  backswingMetric: SwingMetric | undefined;
  downswingMetric: SwingMetric | undefined;
  fps: number;
  /** The clip is slowed down: seconds are not real time, so time references are not shown. */
  slowMotion: boolean;
}

const ratio = (v: number) => `${v.toFixed(1)} : 1`;
const secs = (v: number) => `${v.toFixed(2)} s`;

/** Tempo is the hero: the ratio large, the two durations under it, the pro range below. */
export function TempoPanel({ tempo, ratioMetric, backswingMetric, downswingMetric, fps, slowMotion }: Props) {
  // Each event is located to the nearest frame, so a duration between two events is +/- one frame.
  const resolution = 1 / fps;
  return (
    <section aria-labelledby="tempo-title" className="rounded-md border border-line bg-panel p-4 sm:p-5">
      <h2 id="tempo-title" className="text-[14px] text-muted">
        Tempo, backswing to downswing
      </h2>
      <p className="num mt-1 text-[56px] leading-none font-medium tracking-[-0.02em] [font-stretch:118%] sm:text-[64px]">
        {Number.isFinite(tempo.ratio) ? ratio(tempo.ratio) : "n/a"}
      </p>
      <dl className="mt-4 grid grid-cols-2 gap-4">
        <div>
          <dt className="text-[13px] text-muted">Backswing</dt>
          <dd className="num text-[20px]">{secs(tempo.backswingS)}</dd>
        </div>
        <div>
          <dt className="text-[13px] text-muted">Downswing</dt>
          <dd className="num text-[20px]">
            {secs(tempo.downswingS)}
            <span className="ml-1 text-[13px] text-faint">± {resolution.toFixed(3)} s</span>
          </dd>
        </div>
      </dl>
      <p className="mt-1 text-[12px] text-faint">
        ± one frame at {fps.toFixed(fps % 1 ? 2 : 0)} fps: each event is placed on the nearest frame.
      </p>

      {ratioMetric?.reference && (
        <div className="mt-5">
          <p className="mb-1.5 text-[13px] text-muted">
            Pro range, 10th to 90th percentile{" "}
            <span className="num text-faint">(n = {ratioMetric.reference.n})</span>
          </p>
          <ReferenceBand value={tempo.ratio} reference={ratioMetric.reference} format={ratio} referenceName="pro range" />
        </div>
      )}
      {!slowMotion && backswingMetric?.reference && downswingMetric?.reference && (
        <div className="mt-3 grid grid-cols-2 gap-4">
          <div>
            <p className="mb-1.5 text-[12px] text-faint">Backswing</p>
            <ReferenceBand value={tempo.backswingS} reference={backswingMetric.reference} format={secs} referenceName="pro range" />
          </div>
          <div>
            <p className="mb-1.5 text-[12px] text-faint">Downswing</p>
            <ReferenceBand value={tempo.downswingS} reference={downswingMetric.reference} format={secs} referenceName="pro range" />
          </div>
        </div>
      )}
      {slowMotion && (
        <p className="mt-4 border-l-2 border-warn pl-3 text-[13px] text-muted">
          This clip is slowed down, so the seconds are stretched. The ratio does not depend on playback speed.
        </p>
      )}
    </section>
  );
}
