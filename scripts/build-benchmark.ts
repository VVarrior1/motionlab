/**
 * Builds src/data/benchmark.json (what the /benchmark page shows) from the measured results:
 *   ml/results.json                    written by `ml/evaluate.py --results`
 *   ml/runs/heuristic/split{1..4}.json written by
 *     `npx tsx scripts/eval-golfdb.ts --split K --predictor heuristic --json`
 *
 * Nothing in the page's tables is typed by hand: re-run the evaluation, then this script.
 * Usage: npx tsx scripts/build-benchmark.ts
 */
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { SWING_EVENTS } from "../src/engine/types";

const root = resolve(import.meta.dirname, "..");
const read = (p: string) => JSON.parse(readFileSync(resolve(root, p), "utf8"));
const pct = (v: number) => Math.round(v * 1000) / 10;

const results = read("ml/results.json");
const official = results.official_argmax;
const swingnet = results.baselines.swingnet;

const heuristicSplits: number[] = [1, 2, 3, 4].map((k) => read(`ml/runs/heuristic/split${k}.json`).heuristic.pce);
const heuristicMean = heuristicSplits.reduce((a, b) => a + b, 0) / heuristicSplits.length;

const benchmark = {
  dataset: {
    name: "GolfDB",
    clips: 1400,
    licence: "CC BY-NC 4.0",
    url: "https://github.com/wmcnally/golfdb",
  },
  protocol:
    "GolfDB's own protocol. For each of the 8 events the predicted frame is the one with the highest score; " +
    "it is correct if it lands within max(round((impact - address) / 30), 1) frames of the hand label, which is one frame " +
    "for a real-time 30 fps clip. PCE is the share of correct events. Four folds: train on three of the dataset's splits, " +
    "test on the fourth, and average. The last training epoch is scored, so the test split never picks a checkpoint.",
  models: [
    {
      name: "Event model (this repo)",
      pce: pct(official.mean_of_splits_pce),
      params: results.model.parameters,
      input: "Pose landmarks only",
      note: `Mean of 4 held-out splits (${Object.values<number>(official.per_split_pce).map((v) => pct(v).toFixed(1)).join(", ")}). The TypeScript path that ships in the app reproduces the same numbers.`,
      sourceUrl: null,
    },
    {
      name: "SwingNet-160 (published)",
      pce: pct(swingnet.pce_mean_of_4_splits),
      params: swingnet.parameters,
      input: "RGB frames, 160x160",
      note: "From Table 2 of the GolfDB paper. Not re-run here. It reads pixels, so it can see the club.",
      sourceUrl: "https://arxiv.org/abs/1903.06528",
    },
    {
      name: "Rule-based fallback (this repo)",
      pce: pct(heuristicMean),
      params: 0,
      input: "Pose landmarks only",
      note: `Hand-written kinematic rules, mean of the 4 splits (${heuristicSplits.map((v) => pct(v).toFixed(1)).join(", ")}). Its three constants were fitted on splits 2 to 4.`,
      sourceUrl: null,
    },
  ],
  perEvent: SWING_EVENTS.map((event) => ({
    event,
    pce: pct(official.per_event_pce[event]),
    maeFrames: Math.round(official.per_event_mae_frames[event] * 100) / 100,
  })),
  byView: ["face-on", "down-the-line", "other"].map((view) => ({
    view: `${view} (${official.groups[view].clips} clips)`,
    pce: pct(official.groups[view].pce),
  })),
  bySpeed: [
    { label: `Real-time (${official.groups["real-time"].clips})`, pce: pct(official.groups["real-time"].pce) },
    { label: `Slow motion (${official.groups["slow-motion"].clips})`, pce: pct(official.groups["slow-motion"].pce) },
  ],
  pose: { model: "MediaPipe Pose Landmarker (full)", backend: "CPU (Python) for the dataset run" },
  notes: [
    "The comparison with SwingNet is not like for like. SwingNet learns from pixels end to end; this model sits on top of a pretrained pose network and never sees the club or the ball.",
    "Address and finish are the weak events for both models: they are loosely defined (the last still frame, the first settled frame) and here they must be read from the body alone.",
    "Training length and learning rate were chosen from three short runs scored on split 1, so split 1 is not perfectly untouched. The other three splits are.",
    "Accuracy is measured on GolfDB's broadcast and range footage. Phone video cut by the app's swing finder is covered by augmentation only; it has not been measured.",
  ],
};

writeFileSync(resolve(root, "src/data/benchmark.json"), `${JSON.stringify(benchmark, null, 2)}\n`);
console.log(`event model ${benchmark.models[0].pce}%, SwingNet ${benchmark.models[1].pce}%, rules ${benchmark.models[2].pce}%`);
