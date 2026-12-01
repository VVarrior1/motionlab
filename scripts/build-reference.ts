/**
 * Build src/engine/swing/reference.json: tour reference ranges for every swing metric, computed
 * by the engine's own metric code over GolfDB (McNally et al., CVPRW 2019) pose tracks at their
 * hand-labelled event frames, per camera view.
 *
 *   npx tsx scripts/build-reference.ts
 *
 * Reads ml/data/tracks (written by ml/export_tracks.py). Tempo metrics use real-time clips only
 * (slow == 0); position metrics use every clip, since slow motion does not change a position.
 * Also prints the view classifier's accuracy against GolfDB's view labels.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Landmark, PoseFrame, PoseTrack } from "../src/engine/types";
import { smoothTrack } from "../src/engine/filters/oneEuro";
import { classifyView } from "../src/engine/swing/view";
import { computeMetrics, type KnownView, type MetricId, type ReferenceRange } from "../src/engine/swing/metrics";

interface ManifestRow {
  id: number;
  frames: number;
  events: number[];
  view: string;
  slow: number;
  split: number;
}

const ROOT = join(__dirname, "..");
const TRACKS = join(ROOT, "ml", "data", "tracks");
const OUT = join(ROOT, "src", "engine", "swing", "reference.json");
const CHANNELS = 7; // x, y, z, visibility, wx, wy, wz
const TIMING: ReadonlySet<MetricId> = new Set(["backswing_time", "downswing_time", "tempo_ratio"]);

function loadTrack(row: ManifestRow): PoseTrack {
  const buf = readFileSync(join(TRACKS, `${row.id}.f32`));
  const a = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const frames: PoseFrame[] = [];
  for (let t = 0; t < row.frames; t++) {
    const img: Landmark[] = [];
    const world: Landmark[] = [];
    let any = false;
    for (let j = 0; j < 33; j++) {
      const o = (t * 33 + j) * CHANNELS;
      img.push({ x: a[o], y: a[o + 1], z: a[o + 2], v: a[o + 3] });
      world.push({ x: a[o + 4], y: a[o + 5], z: a[o + 6], v: a[o + 3] });
      any ||= a[o] !== 0 || a[o + 1] !== 0;
    }
    // export_tracks.py stores undetected frames as all zeros.
    frames.push({ t: (t * 1000) / 30, img, world, ok: any });
  }
  // GolfDB's 160x160 clips play at 30 fps; slow-motion clips are not re-timed.
  return { fps: 30, width: 160, height: 160, frames };
}

/** Percentile with linear interpolation between order statistics. */
function percentile(sorted: number[], p: number): number {
  const k = (sorted.length - 1) * p;
  const lo = Math.floor(k);
  const hi = Math.ceil(k);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (k - lo);
}

function range(values: number[]): ReferenceRange {
  const s = [...values].sort((a, b) => a - b);
  const round = (v: number) => Math.round(v * 1000) / 1000;
  return { median: round(percentile(s, 0.5)), p10: round(percentile(s, 0.1)), p90: round(percentile(s, 0.9)), n: s.length };
}

function main(): void {
  const manifest = JSON.parse(readFileSync(join(TRACKS, "manifest.json"), "utf8")) as ManifestRow[];
  const values = new Map<string, number[]>();
  const confusion: Record<string, Record<string, number>> = {};
  const heldOut = { correct: 0, total: 0 };
  const handedness: Record<string, number> = {};

  for (const row of manifest) {
    const track = smoothTrack(loadTrack(row));
    const est = classifyView(track, row.events[0], row.events[3]);
    (confusion[row.view] ??= {})[est.view] = (confusion[row.view][est.view] ?? 0) + 1;
    if (row.view === "other") continue;
    const view = row.view as KnownView;
    if (row.split === 1) {
      heldOut.total++;
      if (est.view === view) heldOut.correct++;
    }
    handedness[est.handedness] = (handedness[est.handedness] ?? 0) + 1;
    const metrics = computeMetrics(track, { frames: row.events, confidence: row.events.map(() => 1) }, view, est.handedness, {
      withReference: false,
    });
    for (const m of metrics) {
      if (TIMING.has(m.id) && row.slow !== 0) continue;
      const key = `${m.id}|${view}`;
      const list = values.get(key) ?? [];
      list.push(m.value);
      values.set(key, list);
    }
  }

  const out: Record<string, Record<string, ReferenceRange>> = {};
  for (const [key, list] of values) {
    const [id, view] = key.split("|");
    (out[id] ??= {})[view] = range(list);
  }
  const reference = {
    source:
      "GolfDB (McNally et al., CVPRW 2019): MediaPipe Pose on the 160x160 clips, measured at the hand-labelled event frames. " +
      "Tempo from real-time clips only.",
    generated: new Date().toISOString().slice(0, 10),
    metrics: out,
  };
  writeFileSync(OUT, `${JSON.stringify(reference, null, 2)}\n`);

  console.log(`wrote ${OUT}`);
  console.log("view classifier vs GolfDB labels (rows = label, columns = predicted):");
  for (const [label, row] of Object.entries(confusion)) console.log(`  ${label.padEnd(14)} ${JSON.stringify(row)}`);
  let correct = 0, total = 0;
  for (const label of ["face-on", "down-the-line"]) {
    for (const [pred, n] of Object.entries(confusion[label] ?? {})) {
      total += n;
      if (pred === label) correct += n;
    }
  }
  console.log(`  accuracy, face-on + down-the-line, all splits: ${correct}/${total} = ${((100 * correct) / total).toFixed(2)}%`);
  console.log(
    `  accuracy, split 1 only (thresholds were set on splits 2-4): ${heldOut.correct}/${heldOut.total} = ` +
      `${((100 * heldOut.correct) / heldOut.total).toFixed(2)}%`,
  );
  console.log(`handedness found (labelled views): ${JSON.stringify(handedness)}`);
  for (const view of ["face-on", "down-the-line"]) {
    const t = out.tempo_ratio?.[view];
    const b = out.backswing_time?.[view];
    const d = out.downswing_time?.[view];
    if (t && b && d) {
      console.log(
        `tempo ${view}, real-time clips (n = ${t.n}): ratio median ${t.median} (p10 ${t.p10}, p90 ${t.p90}); ` +
          `backswing median ${b.median} s; downswing median ${d.median} s`,
      );
    }
  }
  const allRatios = ["face-on", "down-the-line"].flatMap((v) => values.get(`tempo_ratio|${v}`) ?? []);
  console.log(`tempo ratio, all real-time face-on + down-the-line clips: ${JSON.stringify(range(allRatios))}`);
}

main();
