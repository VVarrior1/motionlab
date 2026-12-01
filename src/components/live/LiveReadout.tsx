import type { Backend } from "@/pose/runtime";

interface Props {
  inferenceMs: number | null;
  fps: number | null;
  backend: Backend | null;
}

/** What the model is costing on this device right now. */
export function LiveReadout({ inferenceMs, fps, backend }: Props) {
  return (
    <dl className="num flex gap-4 text-[12px] text-muted" aria-label="Pose model performance">
      <div className="flex gap-1">
        <dt>Inference</dt>
        <dd className="text-ink">{inferenceMs === null ? "–" : `${inferenceMs.toFixed(1)} ms`}</dd>
      </div>
      <div className="flex gap-1">
        <dt>Analysed</dt>
        <dd className="text-ink">{fps === null ? "–" : `${fps.toFixed(0)} fps`}</dd>
      </div>
      <div className="flex gap-1">
        <dt>Backend</dt>
        <dd className="text-ink">{backend ?? "–"}</dd>
      </div>
    </dl>
  );
}
