"use client";

import { useState } from "react";
import { analyzeSwing, smoothTrack } from "@/engine";
import { predictEvents } from "@/engine/swing/model";
import { createPoseRuntime, type Backend } from "@/pose/runtime";
import { extractPoseTrack, openVideo } from "@/pose/videoFile";
import { median, percentile } from "@/lib/stats";
import { SWING_SAMPLES } from "@/lib/samples";

interface Measured {
  backend: Backend;
  setupMs: number;
  frames: number;
  detected: number;
  inferenceMedianMs: number;
  inferenceP95Ms: number;
  /** Frames per second if the model ran back to back: 1000 / mean inference time. */
  inferenceFps: number;
  /** Frames per second of the whole file pass, including seeking and decoding. */
  fileFps: number;
  eventModelMs: number;
  analysisMs: number;
}

const REPEATS = 10;

function timeMedian(fn: () => void, repeats: number): number {
  const times: number[] = [];
  for (let i = 0; i < repeats; i++) {
    const t0 = performance.now();
    fn();
    times.push(performance.now() - t0);
  }
  return median(times);
}

/** Measures the pose model and the event model on the visitor's own device, on a sample clip. */
export function BenchmarkLive() {
  const [state, setState] = useState<
    { kind: "idle" } | { kind: "running"; done: number; total: number } | { kind: "done"; m: Measured } | { kind: "error"; message: string }
  >({ kind: "idle" });
  const sample = SWING_SAMPLES[0];

  const run = async () => {
    setState({ kind: "running", done: 0, total: 0 });
    try {
      const t0 = performance.now();
      const [runtime, video] = await Promise.all([createPoseRuntime(), openVideo(sample.src)]);
      const setupMs = performance.now() - t0;
      try {
        const tPass = performance.now();
        const { track, inferenceMs } = await extractPoseTrack(video, runtime, {
          onFrame: (k, total) => setState({ kind: "running", done: k + 1, total }),
        });
        const passS = (performance.now() - tPass) / 1000;
        const smoothed = smoothTrack(track);
        const mean = inferenceMs.reduce((a, b) => a + b, 0) / inferenceMs.length;
        setState({
          kind: "done",
          m: {
            backend: runtime.backend,
            setupMs,
            frames: track.frames.length,
            detected: track.frames.filter((f) => f.ok).length,
            inferenceMedianMs: median(inferenceMs),
            inferenceP95Ms: percentile(inferenceMs, 95),
            inferenceFps: 1000 / mean,
            fileFps: track.frames.length / passS,
            eventModelMs: timeMedian(() => predictEvents(smoothed), REPEATS),
            analysisMs: timeMedian(() => analyzeSwing(track), REPEATS),
          },
        });
      } finally {
        runtime.close();
      }
    } catch (err) {
      setState({ kind: "error", message: err instanceof Error ? err.message : String(err) });
    }
  };

  const m = state.kind === "done" ? state.m : null;
  const rows: [string, string, string][] = m
    ? [
        ["Pose backend", m.backend, "GPU when WebGL works, otherwise the CPU (WASM) build."],
        ["Pose inference, median", `${m.inferenceMedianMs.toFixed(1)} ms`, `per frame, ${m.frames} frames of the ${sample.durationS} s sample`],
        ["Pose inference, 95th percentile", `${m.inferenceP95Ms.toFixed(1)} ms`, "the slow frames a live view has to absorb"],
        ["Inference-only rate", `${m.inferenceFps.toFixed(0)} fps`, "1000 / mean inference time"],
        ["File analysis rate", `${m.fileFps.toFixed(0)} fps`, "the whole pass, including seeking to every frame"],
        ["Event model", `${m.eventModelMs.toFixed(1)} ms`, `one clip, median of ${REPEATS} runs`],
        ["Full swing analysis", `${m.analysisMs.toFixed(1)} ms`, `smoothing, events, view, metrics; median of ${REPEATS}`],
        ["Model and runtime start-up", `${m.setupMs.toFixed(0)} ms`, "includes the download on a first visit"],
        ["Pose found", `${m.detected} of ${m.frames} frames`, ""],
      ]
    : [];

  return (
    <section
      aria-labelledby="live-title"
      className="rounded-md border border-line bg-panel p-4 sm:p-5"
      data-bench={state.kind}
      data-inference-median={m?.inferenceMedianMs}
      data-inference-p95={m?.inferenceP95Ms}
      data-inference-fps={m?.inferenceFps}
      data-file-fps={m?.fileFps}
      data-event-model-ms={m?.eventModelMs}
      data-analysis-ms={m?.analysisMs}
      data-backend={m?.backend}
    >
      <div className="flex flex-wrap items-baseline gap-3">
        <h2 id="live-title" className="text-[17px] font-medium">
          On this device
        </h2>
        <button
          type="button"
          onClick={run}
          disabled={state.kind === "running"}
          className="ml-auto rounded-sm bg-ink px-4 py-2 text-[14px] font-medium text-canvas hover:bg-white disabled:opacity-50"
        >
          {state.kind === "done" ? "Measure again" : "Measure"}
        </button>
      </div>
      <p className="mt-1 max-w-[65ch] text-[14px] text-muted">
        Runs the pose model on every frame of the face-on sample clip in this browser, then times the event model and the
        full analysis on the result. Nothing is sent anywhere.
      </p>
      {state.kind === "running" && (
        <p className="num mt-4 text-[14px] text-muted" role="status">
          {state.total ? `Frame ${state.done} of ${state.total}` : "Loading the pose model"}
        </p>
      )}
      {state.kind === "error" && (
        <p className="mt-4 text-[14px] text-warn" role="alert">
          {state.message}
        </p>
      )}
      {m && (
        <dl className="mt-4 divide-y divide-line">
          {rows.map(([label, value, note]) => (
            <div key={label} className="grid grid-cols-[1fr_auto] gap-x-4 py-2 sm:grid-cols-[16rem_8rem_1fr]">
              <dt className="text-[14px] text-muted">{label}</dt>
              <dd className="num text-right text-[15px] sm:text-left">{value}</dd>
              <dd className="col-span-2 text-[12px] text-faint sm:col-span-1">{note}</dd>
            </div>
          ))}
        </dl>
      )}
    </section>
  );
}
