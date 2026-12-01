/**
 * Swing metrics: tempo and body positions at address, top and impact.
 *
 * Each metric states which camera views it is valid in. A measurement made in the image plane
 * only means something when the movement happens in that plane: sideways sway is visible
 * face-on, forward bend down-the-line. Rotations and the lead-arm bend come from MediaPipe's
 * monocular 3D (world) landmarks in either view and are flagged as estimates.
 *
 * Distances are reported relative to the golfer's own shoulder width, so they do not depend on
 * how far the camera is: the shoulder width in pixels is the 3D (world) shoulder width times
 * the image scale fitted at address (geometry.pixelsPerMetre), which stays correct when the
 * shoulders are side-on to the camera.
 */
import { LM, type PoseFrame, type PoseTrack, type SwingEvents } from "../types";
import {
  RAD_TO_DEG, hipMidPixels, hipYaw, jointAngle2D, jointAngle3D, midPixels, pixelsPerMetre, shoulderMidPixels,
  shoulderWidthWorld, shoulderYaw, toPixels, wrapDeg, type Vec2,
} from "../geometry";
import type { CameraView, Handedness } from "./view";
import referenceFile from "./reference.json";

export type MetricId =
  | "backswing_time"
  | "downswing_time"
  | "tempo_ratio"
  | "shoulder_turn_top"
  | "hip_turn_top"
  | "x_factor_top"
  | "lead_arm_bend_top"
  | "head_sway_top"
  | "head_sway_impact"
  | "head_lift_top"
  | "head_lift_impact"
  | "forward_bend_change"
  | "hand_height_top"
  | "knee_flex_address"
  | "stance_width"
  | "hip_sway_top"
  | "hip_sway_impact";

/** s = seconds, deg = degrees, pct_shoulder = % of shoulder width, shoulder_widths = multiples of it. */
export type MetricUnit = "s" | "ratio" | "deg" | "pct_shoulder" | "shoulder_widths";

/** The two views a metric can be valid in ('unknown' is never valid on its own). */
export type KnownView = Exclude<CameraView, "unknown">;

export interface ReferenceRange {
  median: number;
  p10: number;
  p90: number;
  /** Number of swings the range was computed from. */
  n: number;
}

export interface SwingMetric {
  id: MetricId;
  label: string;
  value: number;
  unit: MetricUnit;
  /** One line: how the number is measured. */
  how: string;
  /** Mean visibility (0..1) of the landmarks the metric used, at the frames it used. */
  confidence: number;
  /** True for values from monocular 3D landmarks: approximate, useful for comparing swings. */
  estimate: boolean;
  /** Camera views in which this metric is meaningful. */
  views: KnownView[];
  /** Tour reference for this metric in the analysed view, or null when none is available. */
  reference: ReferenceRange | null;
}

interface ReferenceFile {
  source: string;
  generated: string;
  metrics: Partial<Record<MetricId, Partial<Record<KnownView, ReferenceRange>>>>;
}

const REFERENCE = referenceFile as ReferenceFile;

/** Where the reference ranges came from (shown next to them in the UI). */
export const REFERENCE_SOURCE: string = REFERENCE.source;

/** Tour reference range for a metric in a view, or null. */
export function referenceFor(id: MetricId, view: CameraView): ReferenceRange | null {
  if (view === "unknown") return null;
  return REFERENCE.metrics[id]?.[view] ?? null;
}

interface Context {
  track: PoseTrack;
  frames: { address: number; top: number; impact: number };
  view: CameraView;
  handedness: Handedness;
  /** Shoulder width in pixels at address (world width × fitted image scale). */
  shoulderPx: number;
}

/** A measured value plus the (frame, landmarks) it depended on, for the confidence score. */
interface Measured {
  value: number;
  used: [frame: number, landmarks: readonly number[]][];
}

interface MetricDefinition {
  id: MetricId;
  label: string;
  unit: MetricUnit;
  how: string;
  estimate: boolean;
  views: KnownView[];
  /** Needs to know the lead side (skipped when handedness is unknown). */
  needsHandedness: boolean;
  measure: (c: Context) => Measured | null;
}

const HEAD = [LM.NOSE, LM.LEFT_EYE, LM.RIGHT_EYE, LM.LEFT_EAR, LM.RIGHT_EAR] as const;
const SHOULDERS = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER] as const;
const HIPS = [LM.LEFT_HIP, LM.RIGHT_HIP] as const;
const TRUNK = [...SHOULDERS, ...HIPS] as const;

function frameAt(c: Context, i: number): PoseFrame {
  return c.track.frames[i];
}

/** Mean pixel position of several image landmarks. */
function centroidPx(f: PoseFrame, idx: readonly number[], W: number, H: number): Vec2 {
  let x = 0, y = 0;
  for (const i of idx) {
    x += f.img[i].x * W;
    y += f.img[i].y * H;
  }
  return { x: x / idx.length, y: y / idx.length };
}

function seconds(c: Context, a: number, b: number): number {
  return (c.track.frames[b].t - c.track.frames[a].t) / 1000;
}

/** +1 when the target is toward image right in a face-on view (right-handed), -1 when left. */
function targetSign(c: Context): number {
  return c.handedness === "left" ? -1 : 1;
}

function lead(c: Context) {
  const right = c.handedness === "left";
  return {
    shoulder: right ? LM.RIGHT_SHOULDER : LM.LEFT_SHOULDER,
    elbow: right ? LM.RIGHT_ELBOW : LM.LEFT_ELBOW,
    wrist: right ? LM.RIGHT_WRIST : LM.LEFT_WRIST,
  };
}

function trailLeg(c: Context) {
  const left = c.handedness === "left";
  return {
    hip: left ? LM.LEFT_HIP : LM.RIGHT_HIP,
    knee: left ? LM.LEFT_KNEE : LM.RIGHT_KNEE,
    ankle: left ? LM.LEFT_ANKLE : LM.RIGHT_ANKLE,
  };
}

/** Sideways displacement toward the target between two frames, % of shoulder width (face-on). */
function swayPct(c: Context, idx: readonly number[], from: number, to: number): Measured {
  const { width: W, height: H } = c.track;
  const a = centroidPx(frameAt(c, from), idx, W, H);
  const b = centroidPx(frameAt(c, to), idx, W, H);
  return { value: ((b.x - a.x) * targetSign(c) * 100) / c.shoulderPx, used: [[from, idx], [to, idx]] };
}

/** Upward displacement between two frames, % of shoulder width. */
function liftPct(c: Context, idx: readonly number[], from: number, to: number): Measured {
  const { width: W, height: H } = c.track;
  const a = centroidPx(frameAt(c, from), idx, W, H);
  const b = centroidPx(frameAt(c, to), idx, W, H);
  return { value: ((a.y - b.y) * 100) / c.shoulderPx, used: [[from, idx], [to, idx]] };
}

function turn(c: Context, yaw: (f: PoseFrame) => number, idx: readonly number[]): Measured {
  const { address, top } = c.frames;
  return {
    value: Math.abs(wrapDeg(yaw(frameAt(c, top)) - yaw(frameAt(c, address)))),
    used: [[address, idx], [top, idx]],
  };
}

/** Forward bend of the trunk in the image: angle of hip midpoint -> shoulder midpoint from vertical. */
function forwardBend2D(c: Context, i: number): number {
  const { width: W, height: H } = c.track;
  const f = frameAt(c, i);
  const hip = hipMidPixels(f, W, H);
  const sh = shoulderMidPixels(f, W, H);
  return Math.abs(Math.atan2(sh.x - hip.x, hip.y - sh.y) * RAD_TO_DEG);
}

const BOTH: KnownView[] = ["face-on", "down-the-line"];

export const METRIC_DEFINITIONS: readonly MetricDefinition[] = [
  {
    id: "backswing_time",
    label: "Backswing time",
    unit: "s",
    how: "Time from address to the top of the backswing, in the video's own timeline.",
    estimate: false,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => ({ value: seconds(c, c.frames.address, c.frames.top), used: [] }),
  },
  {
    id: "downswing_time",
    label: "Downswing time",
    unit: "s",
    how: "Time from the top of the backswing to impact, in the video's own timeline.",
    estimate: false,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => ({ value: seconds(c, c.frames.top, c.frames.impact), used: [] }),
  },
  {
    id: "tempo_ratio",
    label: "Tempo (backswing : downswing)",
    unit: "ratio",
    how: "Backswing time divided by downswing time. Slow motion stretches both equally, so the ratio still holds.",
    estimate: false,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => {
      const down = seconds(c, c.frames.top, c.frames.impact);
      if (down <= 0) return null;
      return { value: seconds(c, c.frames.address, c.frames.top) / down, used: [] };
    },
  },
  {
    id: "shoulder_turn_top",
    label: "Shoulder turn at top",
    unit: "deg",
    how: "Rotation of the shoulder line about the vertical axis from address to the top, from 3D landmarks.",
    estimate: true,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => turn(c, shoulderYaw, SHOULDERS),
  },
  {
    id: "hip_turn_top",
    label: "Hip turn at top",
    unit: "deg",
    how: "Rotation of the hip line about the vertical axis from address to the top, from 3D landmarks.",
    estimate: true,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => turn(c, hipYaw, HIPS),
  },
  {
    id: "x_factor_top",
    label: "X-factor at top",
    unit: "deg",
    how: "Shoulder turn minus hip turn at the top: how much the upper body has wound up against the hips.",
    estimate: true,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => {
      const s = turn(c, shoulderYaw, SHOULDERS);
      const h = turn(c, hipYaw, HIPS);
      return { value: s.value - h.value, used: [...s.used, ...h.used] };
    },
  },
  {
    id: "lead_arm_bend_top",
    label: "Lead arm bend at top",
    unit: "deg",
    how: "180° minus the 3D angle at the lead elbow at the top. 0° is a straight lead arm.",
    estimate: true,
    views: BOTH,
    needsHandedness: true,
    measure: (c) => {
      const f = frameAt(c, c.frames.top);
      const l = lead(c);
      const angle = jointAngle3D(f.world[l.shoulder], f.world[l.elbow], f.world[l.wrist]);
      return { value: 180 - angle, used: [[c.frames.top, [l.shoulder, l.elbow, l.wrist]]] };
    },
  },
  {
    id: "head_sway_top",
    label: "Head sway at top",
    unit: "pct_shoulder",
    how: "Sideways head movement from address to the top, toward the target positive, in % of shoulder width.",
    estimate: false,
    views: ["face-on"],
    needsHandedness: true,
    measure: (c) => swayPct(c, HEAD, c.frames.address, c.frames.top),
  },
  {
    id: "head_sway_impact",
    label: "Head sway at impact",
    unit: "pct_shoulder",
    how: "Sideways head movement from address to impact, toward the target positive, in % of shoulder width.",
    estimate: false,
    views: ["face-on"],
    needsHandedness: true,
    measure: (c) => swayPct(c, HEAD, c.frames.address, c.frames.impact),
  },
  {
    id: "head_lift_top",
    label: "Head lift at top",
    unit: "pct_shoulder",
    how: "Vertical head movement from address to the top, up positive, in % of shoulder width.",
    estimate: false,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => liftPct(c, HEAD, c.frames.address, c.frames.top),
  },
  {
    id: "head_lift_impact",
    label: "Head lift at impact",
    unit: "pct_shoulder",
    how: "Vertical head movement from address to impact, up positive, in % of shoulder width.",
    estimate: false,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => liftPct(c, HEAD, c.frames.address, c.frames.impact),
  },
  {
    id: "forward_bend_change",
    label: "Posture change at impact",
    unit: "deg",
    how: "Trunk forward bend (hips to shoulders, from vertical) at impact minus at address. Negative = standing up.",
    estimate: false,
    views: ["down-the-line"],
    needsHandedness: false,
    measure: (c) => ({
      value: forwardBend2D(c, c.frames.impact) - forwardBend2D(c, c.frames.address),
      used: [[c.frames.address, TRUNK], [c.frames.impact, TRUNK]],
    }),
  },
  {
    id: "hand_height_top",
    label: "Hand height at top",
    unit: "shoulder_widths",
    how: "Height of the hands above the shoulder midpoint at the top, in shoulder widths.",
    estimate: false,
    views: BOTH,
    needsHandedness: false,
    measure: (c) => {
      const { width: W, height: H } = c.track;
      const f = frameAt(c, c.frames.top);
      const hands = midPixels(f.img[LM.LEFT_WRIST], f.img[LM.RIGHT_WRIST], W, H);
      const sh = shoulderMidPixels(f, W, H);
      return {
        value: (sh.y - hands.y) / c.shoulderPx,
        used: [[c.frames.top, [LM.LEFT_WRIST, LM.RIGHT_WRIST, ...SHOULDERS]]],
      };
    },
  },
  {
    id: "knee_flex_address",
    label: "Knee flex at address",
    unit: "deg",
    how: "180° minus the hip-knee-ankle angle of the trail leg at address, in the image (side-on view).",
    estimate: false,
    views: ["down-the-line"],
    needsHandedness: true,
    measure: (c) => {
      const { width: W, height: H } = c.track;
      const f = frameAt(c, c.frames.address);
      const leg = trailLeg(c);
      const angle = jointAngle2D(f.img[leg.hip], f.img[leg.knee], f.img[leg.ankle], W, H);
      return { value: 180 - angle, used: [[c.frames.address, [leg.hip, leg.knee, leg.ankle]]] };
    },
  },
  {
    id: "stance_width",
    label: "Stance width",
    unit: "shoulder_widths",
    how: "Ankle-to-ankle distance divided by shoulder-to-shoulder distance in the image at address.",
    estimate: false,
    views: ["face-on"],
    needsHandedness: false,
    measure: (c) => {
      const { width: W, height: H } = c.track;
      const f = frameAt(c, c.frames.address);
      const ank = Math.hypot(
        (f.img[LM.LEFT_ANKLE].x - f.img[LM.RIGHT_ANKLE].x) * W,
        (f.img[LM.LEFT_ANKLE].y - f.img[LM.RIGHT_ANKLE].y) * H,
      );
      const a = toPixels(f.img[LM.LEFT_SHOULDER], W, H);
      const b = toPixels(f.img[LM.RIGHT_SHOULDER], W, H);
      return {
        value: ank / Math.hypot(a.x - b.x, a.y - b.y),
        used: [[c.frames.address, [LM.LEFT_ANKLE, LM.RIGHT_ANKLE, ...SHOULDERS]]],
      };
    },
  },
  {
    id: "hip_sway_top",
    label: "Hip sway at top",
    unit: "pct_shoulder",
    how: "Sideways movement of the hip midpoint from address to the top, toward the target positive, in % of shoulder width.",
    estimate: false,
    views: ["face-on"],
    needsHandedness: true,
    measure: (c) => swayPct(c, HIPS, c.frames.address, c.frames.top),
  },
  {
    id: "hip_sway_impact",
    label: "Hip sway at impact",
    unit: "pct_shoulder",
    how: "Sideways movement of the hip midpoint from address to impact, toward the target positive, in % of shoulder width.",
    estimate: false,
    views: ["face-on"],
    needsHandedness: true,
    measure: (c) => swayPct(c, HIPS, c.frames.address, c.frames.impact),
  },
];

function median(values: number[]): number {
  const s = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (s.length === 0) return Number.NaN;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * Shoulder width in pixels at address: median over a few frames of
 * (3D shoulder width in metres × fitted pixels per metre).
 */
export function shoulderWidthPxAt(track: PoseTrack, frame: number): number {
  const vals: number[] = [];
  for (let i = Math.max(0, frame - 2); i <= Math.min(track.frames.length - 1, frame + 2); i++) {
    const f = track.frames[i];
    if (f.ok) vals.push(shoulderWidthWorld(f) * pixelsPerMetre(f, track.width, track.height));
  }
  return median(vals);
}

export interface ComputeMetricsOptions {
  /** Attach tour reference ranges (default true). The reference builder turns this off. */
  withReference?: boolean;
}

/**
 * Compute every metric that is valid for `view`. With an unknown view, only metrics valid in
 * both views are computed; with unknown handedness, metrics that need the lead side are skipped.
 */
export function computeMetrics(
  track: PoseTrack,
  events: SwingEvents,
  view: CameraView,
  handedness: Handedness,
  options: ComputeMetricsOptions = {},
): SwingMetric[] {
  const [address, , , top, , impact] = events.frames;
  const c: Context = {
    track,
    frames: { address, top, impact },
    view,
    handedness,
    shoulderPx: shoulderWidthPxAt(track, address),
  };
  const usedFrames = [address, top, impact];
  if (usedFrames.some((i) => !track.frames[i]?.ok)) {
    // Without a pose at a key frame only the timings can be measured.
    return METRIC_DEFINITIONS.filter((d) => d.unit === "s" || d.unit === "ratio")
      .map((d) => toMetric(d, d.measure(c), c, options))
      .filter((m): m is SwingMetric => m !== null);
  }
  return METRIC_DEFINITIONS.filter((d) => (view === "unknown" ? BOTH.every((v) => d.views.includes(v)) : d.views.includes(view)))
    .filter((d) => !d.needsHandedness || handedness !== "unknown")
    .map((d) => toMetric(d, d.measure(c), c, options))
    .filter((m): m is SwingMetric => m !== null);
}

function toMetric(d: MetricDefinition, m: Measured | null, c: Context, options: ComputeMetricsOptions): SwingMetric | null {
  if (!m || !Number.isFinite(m.value)) return null;
  let vis = 0, count = 0;
  for (const [frame, idx] of m.used) {
    for (const i of idx) {
      vis += c.track.frames[frame].img[i].v;
      count++;
    }
  }
  return {
    id: d.id,
    label: d.label,
    value: m.value,
    unit: d.unit,
    how: d.how,
    // Timings use no landmarks directly; their quality is that of the events they come from.
    confidence: count ? vis / count : 1,
    estimate: d.estimate,
    views: d.views,
    reference: options.withReference === false ? null : referenceFor(d.id, c.view),
  };
}

export interface Tempo {
  backswingS: number;
  downswingS: number;
  ratio: number;
  /**
   * True when the downswing is longer than real swings take. In GolfDB's labels 99% of real-time
   * downswings last at most 0.38 s and the median slow-motion one 1.0 s; above 0.5 s the clip is
   * most likely slowed down, and the seconds (not the ratio) are then in slow-motion time.
   */
  possiblySlowMotion: boolean;
  note: string;
}

const SLOW_MOTION_DOWNSWING_S = 0.5;

export function computeTempo(track: PoseTrack, events: SwingEvents): Tempo {
  const [address, , , top, , impact] = events.frames;
  const t = (i: number) => track.frames[i].t / 1000;
  const backswingS = t(top) - t(address);
  const downswingS = t(impact) - t(top);
  const possiblySlowMotion = downswingS > SLOW_MOTION_DOWNSWING_S;
  return {
    backswingS,
    downswingS,
    ratio: downswingS > 0 ? backswingS / downswingS : Number.NaN,
    possiblySlowMotion,
    note: possiblySlowMotion
      ? "The downswing is longer than real swings take, so this clip is probably slow motion: the seconds are stretched, the ratio is not."
      : "Times are measured in the video's own timeline.",
  };
}

/** Format a metric value with its unit for display, e.g. "92°", "3.1 : 1", "14%", "1.6×". */
export function formatMetricValue(m: Pick<SwingMetric, "value" | "unit">): string {
  switch (m.unit) {
    case "s":
      return `${m.value.toFixed(2)} s`;
    case "ratio":
      return `${m.value.toFixed(1)} : 1`;
    case "deg":
      return `${Math.round(m.value)}°`;
    case "pct_shoulder":
      return `${Math.round(m.value)}%`;
    case "shoulder_widths":
      return `${m.value.toFixed(2)}×`;
  }
}
