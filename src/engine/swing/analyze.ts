/**
 * One call from a pose track of a single swing to everything the swing screen shows.
 */
import type { PoseTrack, SwingEvents } from "../types";
import { SWING_EVENTS } from "../types";
import { hipYaw, shoulderYaw, wrapDeg } from "../geometry";
import { smoothTrack, type PoseSmootherOptions } from "../filters/oneEuro";
import { assessTrack, FULL_BODY, type TrackQuality } from "../quality";
import { predictEvents } from "./model";
import { heuristicEvents } from "./heuristic";
import { classifyView, type CameraView, type Handedness, type ViewEstimate } from "./view";
import { computeMetrics, computeTempo, type SwingMetric, type Tempo } from "./metrics";
import { computeSwingSignals } from "./signals";

export type EventSource = "model" | "heuristic";

export interface AnalyzeOptions {
  /** One-Euro smoothing before analysis (default on). Pass false for already-smoothed tracks. */
  smoothing?: Partial<PoseSmootherOptions> | false;
  /** 'auto' (default) tries the learned model and falls back to the heuristic. */
  events?: "auto" | EventSource;
  /** Override the detected camera view. */
  view?: CameraView;
  /** Override the detected handedness. */
  handedness?: Handedness;
}

/** Per-frame series for charts. `null` where the frame has no pose. */
export interface SwingSeries {
  /** Milliseconds, source timeline. */
  t: number[];
  /** Hands above the hip midpoint, torso lengths. */
  handHeight: (number | null)[];
  /** Hand speed, torso lengths per second. */
  handSpeed: (number | null)[];
  /** Shoulder-line rotation from address about vertical (deg), positive = turning back. Estimate. */
  shoulderTurn: (number | null)[];
  /** Hip-line rotation from address about vertical (deg), positive = turning back. Estimate. */
  hipTurn: (number | null)[];
}

export interface SwingAnalysis {
  /** The smoothed track every number below was computed from. */
  track: PoseTrack;
  events: SwingEvents;
  /** Which detector produced `events`. */
  eventSource: EventSource;
  /** Why the learned model was not used (null when it was, or when the heuristic was requested). */
  modelError: string | null;
  view: ViewEstimate;
  metrics: SwingMetric[];
  tempo: Tempo;
  series: SwingSeries;
  quality: TrackQuality;
}

function checkEvents(e: SwingEvents, n: number): void {
  if (e.frames.length !== SWING_EVENTS.length || e.confidence.length !== SWING_EVENTS.length) {
    throw new Error("event model returned the wrong number of events");
  }
  e.frames.forEach((f, i) => {
    if (!Number.isInteger(f) || f < 0 || f >= n) throw new Error(`event ${SWING_EVENTS[i]} at invalid frame ${f}`);
    if (i > 0 && f < e.frames[i - 1]) throw new Error("event model returned events out of order");
  });
}

function detectEvents(track: PoseTrack, mode: AnalyzeOptions["events"]): {
  events: SwingEvents;
  source: EventSource;
  modelError: string | null;
} {
  if (mode === "heuristic") return { events: heuristicEvents(track), source: "heuristic", modelError: null };
  try {
    const events = predictEvents(track);
    checkEvents(events, track.frames.length);
    return { events, source: "model", modelError: null };
  } catch (err) {
    if (mode === "model") throw err;
    const message = err instanceof Error ? err.message : String(err);
    return { events: heuristicEvents(track), source: "heuristic", modelError: message };
  }
}

function buildSeries(track: PoseTrack, address: number, top: number): SwingSeries {
  const s = computeSwingSignals(track);
  const a = track.frames[address];
  const rel = (yaw: (f: PoseTrack["frames"][number]) => number) =>
    track.frames.map((f) => (f.ok && a.ok ? wrapDeg(yaw(f) - yaw(a)) : null));
  const shoulder = rel(shoulderYaw);
  const hip = rel(hipYaw);
  // Turning back is clockwise from above for a right-hander and counter-clockwise for a
  // left-hander; using the sign at the top makes "back" positive for both.
  const sign = (shoulder[top] ?? 0) < 0 ? -1 : 1;
  const flip = (v: number | null) => (v === null ? null : v * sign);
  const ifDetected = (v: number, i: number) => (s.detected[i] ? v : null);
  return {
    t: s.t,
    handHeight: s.handHeight.map(ifDetected),
    handSpeed: s.handSpeed.map(ifDetected),
    shoulderTurn: shoulder.map(flip),
    hipTurn: hip.map(flip),
  };
}

/**
 * Analyse a track containing one swing (use findSwingWindows / SwingAutoCapture to cut longer
 * recordings). Throws when the track has too few frames with a pose to find the swing.
 */
export function analyzeSwing(input: PoseTrack, options: AnalyzeOptions = {}): SwingAnalysis {
  const track = options.smoothing === false ? input : smoothTrack(input, options.smoothing ?? {});
  const { events, source, modelError } = detectEvents(track, options.events ?? "auto");
  const [address, , , top] = events.frames;
  const detected = classifyView(track, address, top);
  const view: ViewEstimate = {
    ...detected,
    view: options.view ?? detected.view,
    handedness: options.handedness ?? detected.handedness,
  };
  return {
    track,
    events,
    eventSource: source,
    modelError,
    view,
    metrics: computeMetrics(track, events, view.view, view.handedness),
    tempo: computeTempo(track, events),
    series: buildSeries(track, address, top),
    quality: assessTrack(track, FULL_BODY),
  };
}
