/**
 * Per-frame kinematic signals shared by the swing event detector, the swing finder and the charts.
 *
 * Distances are in torso lengths measured in the image (pixels), using the MEDIAN torso length of
 * the track. A per-frame torso length would shrink as the golfer bends over, which would make the
 * hands look like they move when they do not.
 */
import { LM, type PoseFrame, type PoseTrack } from "../types";
import { midPixels, torsoLengthPixels, type Vec2 } from "../geometry";

/** Landmarks a frame needs for hand and trunk signals. */
export const SWING_CORE: readonly number[] = [
  LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_WRIST, LM.RIGHT_WRIST, LM.LEFT_HIP, LM.RIGHT_HIP,
];

export interface SwingSignals {
  /** Timestamps (ms), copied from the track. */
  t: number[];
  /** Frame has a pose. Signals of frames without one are filled by linear interpolation. */
  detected: boolean[];
  /** Median image torso length (px) over detected frames: the unit of every distance below. */
  torsoPx: number;
  /** Midpoint of the two wrists (px). Both hands hold the grip, so this is "the hands". */
  hands: Vec2[];
  /** Hands above the hip midpoint, in torso lengths. */
  handHeight: number[];
  /** Hands above the shoulder midpoint, in torso lengths (0 = shoulder height). */
  handAboveShoulders: number[];
  /** Hands above the left / right shoulder, in torso lengths. Lead arm parallel to the ground ≈ 0. */
  handAboveLeftShoulder: number[];
  handAboveRightShoulder: number[];
  /** Hand speed in torso lengths per second (of the track's timeline). */
  handSpeed: number[];
}

function median(values: number[]): number {
  if (values.length === 0) return Number.NaN;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Replace NaN runs by linear interpolation between the nearest finite neighbours (edges are held). */
export function fillGaps(values: number[]): number[] {
  const out = [...values];
  const n = out.length;
  let prev = -1;
  for (let i = 0; i <= n; i++) {
    if (i < n && !Number.isFinite(out[i])) continue;
    if (i - prev > 1) {
      for (let k = prev + 1; k < i; k++) {
        if (prev < 0 && i >= n) out[k] = Number.NaN;
        else if (prev < 0) out[k] = out[i];
        else if (i >= n) out[k] = out[prev];
        else out[k] = out[prev] + ((out[i] - out[prev]) * (k - prev)) / (i - prev);
      }
    }
    prev = i;
  }
  return out;
}

/** Centred moving average over `radius` frames each side (shorter at the ends). */
export function movingAverage(values: number[], radius: number): number[] {
  if (radius <= 0) return [...values];
  return values.map((_, i) => {
    let s = 0, c = 0;
    for (let k = Math.max(0, i - radius); k <= Math.min(values.length - 1, i + radius); k++) {
      s += values[k];
      c++;
    }
    return s / c;
  });
}

function usable(f: PoseFrame): boolean {
  return f.ok && SWING_CORE.every((i) => Number.isFinite(f.img[i].x) && Number.isFinite(f.img[i].y));
}

export function computeSwingSignals(track: PoseTrack): SwingSignals {
  const { width: W, height: H } = track;
  const detected = track.frames.map(usable);
  const torsoPx = median(
    track.frames.filter((_, i) => detected[i]).map((f) => torsoLengthPixels(f, W, H)),
  );
  const unit = Number.isFinite(torsoPx) && torsoPx > 0 ? torsoPx : Number.NaN;
  const nan = () => Number.NaN;

  const hx: number[] = [], hy: number[] = [];
  const height: number[] = [], aboveMid: number[] = [], aboveL: number[] = [], aboveR: number[] = [];
  track.frames.forEach((f, i) => {
    if (!detected[i]) {
      [hx, hy, height, aboveMid, aboveL, aboveR].forEach((a) => a.push(nan()));
      return;
    }
    const hand = midPixels(f.img[LM.LEFT_WRIST], f.img[LM.RIGHT_WRIST], W, H);
    const hip = midPixels(f.img[LM.LEFT_HIP], f.img[LM.RIGHT_HIP], W, H);
    const shY = ((f.img[LM.LEFT_SHOULDER].y + f.img[LM.RIGHT_SHOULDER].y) / 2) * H;
    hx.push(hand.x);
    hy.push(hand.y);
    // Image y points down, so "above" is a smaller y.
    height.push((hip.y - hand.y) / unit);
    aboveMid.push((shY - hand.y) / unit);
    aboveL.push((f.img[LM.LEFT_SHOULDER].y * H - hand.y) / unit);
    aboveR.push((f.img[LM.RIGHT_SHOULDER].y * H - hand.y) / unit);
  });

  const fx = fillGaps(hx);
  const fy = fillGaps(hy);
  const t = track.frames.map((f) => f.t);
  const handSpeed = fx.map((_, i) => {
    const a = Math.max(0, i - 1);
    const b = Math.min(fx.length - 1, i + 1);
    const dt = (t[b] - t[a]) / 1000;
    if (b === a || dt <= 0) return 0;
    return Math.hypot(fx[b] - fx[a], fy[b] - fy[a]) / unit / dt;
  });

  return {
    t,
    detected,
    torsoPx,
    hands: fx.map((x, i) => ({ x, y: fy[i] })),
    handHeight: fillGaps(height),
    handAboveShoulders: fillGaps(aboveMid),
    handAboveLeftShoulder: fillGaps(aboveL),
    handAboveRightShoulder: fillGaps(aboveR),
    handSpeed: handSpeed.map((v) => (Number.isFinite(v) ? v : 0)),
  };
}

/** Index of the maximum of `values` in [from, to] (inclusive), or -1 for an empty range. */
export function argMax(values: number[], from = 0, to = values.length - 1): number {
  let best = -1;
  for (let i = Math.max(0, from); i <= Math.min(values.length - 1, to); i++) {
    if (Number.isFinite(values[i]) && (best < 0 || values[i] > values[best])) best = i;
  }
  return best;
}

/** Index of the minimum of `values` in [from, to] (inclusive), or -1 for an empty range. */
export function argMin(values: number[], from = 0, to = values.length - 1): number {
  let best = -1;
  for (let i = Math.max(0, from); i <= Math.min(values.length - 1, to); i++) {
    if (Number.isFinite(values[i]) && (best < 0 || values[i] < values[best])) best = i;
  }
  return best;
}

/**
 * First frame in [from, to] (stepping by `step`, ±1) where `values` reaches `level` from the
 * other side, returning whichever of the two frames around the crossing is closer to `level`.
 * Returns -1 when there is no crossing.
 */
export function findCrossing(values: number[], level: number, from: number, to: number, step: 1 | -1 = 1): number {
  for (let i = from; step > 0 ? i < to : i > to; i += step) {
    const a = values[i] - level;
    const b = values[i + step] - level;
    if (a === 0) return i;
    if (Math.sign(a) !== Math.sign(b)) return Math.abs(a) <= Math.abs(b) ? i : i + step;
  }
  return -1;
}
