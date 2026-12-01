/**
 * Score a swing-event predictor on one GolfDB split through the TypeScript engine path.
 *
 *   npx tsx scripts/eval-golfdb.ts --split 1 --weights ml/runs/fold1/weights.json
 *   npx tsx scripts/eval-golfdb.ts --split 1 --predictor heuristic
 *   npx tsx scripts/eval-golfdb.ts --split 1 --weights ml/runs/fold1/weights.json --json
 *   npx tsx scripts/eval-golfdb.ts --split 1 --bench      # time predictEvents on 300-frame clips
 *
 * Reads ml/data/tracks (written by ml/export_tracks.py). Scoring follows the GolfDB / SwingNet
 * protocol (McNally et al. 2019, ml/data/util_ref.py): an event is correct when
 * |pred - label| <= max(round((impact - address) / 30), 1) frames; PCE = mean over clips and
 * events. For the model, "official" decodes each event by its argmax over the clip (the
 * protocol's decoder) and "ordered" is the shipped order-constrained decoder.
 */
import { readFileSync } from "node:fs";
import { cpus } from "node:os";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { SWING_EVENTS, type Landmark, type PoseFrame, type PoseTrack } from "../src/engine/types";
import { createSwingModel } from "../src/engine/swing/model";
import type { SerializedWeights } from "../src/engine/swing/model/net";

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
const CHANNELS = 7; // x, y, z, visibility, wx, wy, wz

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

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
  // GolfDB clips are 160x160 and treated as 30 fps playback (slow motion is not re-timed).
  return { fps: 30, width: 160, height: 160, frames };
}

function tolerance(ev: number[]): number {
  // numpy.round is half-to-even (a 45-frame gap gives 2, not 2 as Math.round would for 1.5
  // but 3 for 2.5); match it so the tolerance is identical to the reference code.
  const q = (ev[5] - ev[0]) / 30;
  const r = Math.abs(q - Math.trunc(q)) === 0.5 ? 2 * Math.round(q / 2) : Math.round(q);
  return Math.max(r, 1);
}

function argmax(a: Float32Array): number {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

interface Predictor {
  /** Event frames per decoder name. */
  predict: (track: PoseTrack) => Record<string, number[]>;
  /** The single call the app makes, for timing. */
  run: (track: PoseTrack) => unknown;
}

async function makePredictor(kind: string, weightsPath: string): Promise<Predictor | null> {
  if (kind === "model") {
    const sw = JSON.parse(readFileSync(weightsPath, "utf8")) as SerializedWeights;
    const model = createSwingModel(sw);
    return {
      predict: (track) => ({
        official: model.eventProbabilities(track).map(argmax),
        ordered: model.predictEvents(track).frames,
      }),
      run: (track) => model.predictEvents(track),
    };
  }
  if (kind === "heuristic") {
    // Written separately as a rule-based baseline; it may not exist in this checkout.
    try {
      const mod = (await import("../src/engine/swing/heuristic" as string)) as {
        heuristicEvents?: (t: PoseTrack) => { frames: number[] };
      };
      const fn = mod.heuristicEvents;
      if (typeof fn !== "function") return null;
      return { predict: (track) => ({ heuristic: fn(track).frames }), run: fn };
    } catch {
      return null;
    }
  }
  throw new Error(`unknown --predictor ${kind} (model | heuristic)`);
}

/** Median wall time of one full prediction (features + network + decoding) on 300-frame clips. */
function benchmark(run: Predictor["run"], rows: ManifestRow[], asJson: boolean): void {
  const FRAMES = 300;
  const tracks = rows
    .filter((r) => r.frames >= FRAMES)
    .slice(0, 10)
    .map((r) => {
      const t = loadTrack(r);
      return { ...t, frames: t.frames.slice(0, FRAMES) };
    });
  for (let i = 0; i < 5; i++) run(tracks[i % tracks.length]); // JIT warm-up
  const times: number[] = [];
  for (let i = 0; i < 50; i++) {
    const t0 = performance.now();
    run(tracks[i % tracks.length]);
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  if (asJson) {
    console.log(JSON.stringify({
      what: `predictEvents (features + network + ordered decoding) on ${FRAMES}-frame GolfDB clips`,
      frames: FRAMES,
      runs: times.length,
      medianMs: times[25],
      p90Ms: times[45],
      node: process.version,
      cpu: cpus()[0]?.model ?? "unknown",
    }));
    return;
  }
  console.log(
    `${FRAMES}-frame clip, ${times.length} runs over ${tracks.length} clips (node ${process.version}): ` +
      `median ${times[25].toFixed(2)} ms, p90 ${times[45].toFixed(2)} ms`,
  );
}

async function main(): Promise<void> {
  const split = Number(arg("split", "1"));
  const kind = arg("predictor", "model");
  const weightsPath = arg("weights", join(ROOT, "src", "engine", "swing", "model", "weights.json"));
  const asJson = process.argv.includes("--json");

  const manifest = JSON.parse(readFileSync(join(TRACKS, "manifest.json"), "utf8")) as ManifestRow[];
  const rows = manifest.filter((r) => r.split === split);
  const predictor = await makePredictor(kind, weightsPath);
  if (!predictor) {
    console.log(`predictor "${kind}" is not available (src/engine/swing/heuristic has no heuristicEvents)`);
    return;
  }
  if (process.argv.includes("--bench")) {
    benchmark(predictor.run, rows, asJson);
    return;
  }
  const { predict } = predictor;

  const correct: Record<string, number[][]> = {};
  const absErr: Record<string, number[][]> = {};
  let ms = 0;
  for (const row of rows) {
    const track = loadTrack(row);
    const tol = tolerance(row.events);
    const t0 = performance.now();
    const preds = predict(track);
    ms += performance.now() - t0;
    for (const [name, frames] of Object.entries(preds)) {
      (correct[name] ??= []).push(frames.map((f, e) => (Math.abs(f - row.events[e]) <= tol ? 1 : 0)));
      (absErr[name] ??= []).push(frames.map((f, e) => Math.abs(f - row.events[e])));
    }
  }

  const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
  const report: Record<string, unknown> = { split, predictor: kind, clips: rows.length, msPerClip: ms / rows.length };
  if (kind === "model") report.weights = weightsPath;
  for (const name of Object.keys(correct)) {
    const c = correct[name];
    report[name] = {
      pce: mean(c.flat()),
      perEvent: Object.fromEntries(SWING_EVENTS.map((ev, e) => [ev, mean(c.map((r) => r[e]))])),
      meanAbsErrorFrames: Object.fromEntries(SWING_EVENTS.map((ev, e) => [ev, mean(absErr[name].map((r) => r[e]))])),
    };
  }
  if (asJson) {
    console.log(JSON.stringify(report));
    return;
  }
  console.log(`split ${split}, ${rows.length} clips, predictor ${kind}, ${(ms / rows.length).toFixed(1)} ms/clip`);
  if (kind === "model" && !process.argv.includes("--weights")) {
    console.log("  note: the shipped weights were trained on all four splits; pass a fold's weights for a held-out score");
  }
  for (const name of Object.keys(correct)) {
    const r = report[name] as { pce: number; perEvent: Record<string, number>; meanAbsErrorFrames: Record<string, number> };
    console.log(`  ${name.padEnd(9)} PCE ${(100 * r.pce).toFixed(2)}%`);
    for (const ev of SWING_EVENTS) {
      console.log(`    ${ev.padEnd(19)} ${(100 * r.perEvent[ev]).toFixed(1).padStart(5)}%   mean |err| ${r.meanAbsErrorFrames[ev].toFixed(2)} frames`);
    }
  }
}

main().catch((e: unknown) => {
  console.error(e);
  process.exit(1);
});
