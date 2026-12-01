/**
 * One-Euro filter (Casiez, Roussel, Vogel: "1€ Filter", CHI 2012).
 *
 * A first-order low-pass filter whose cutoff rises with the signal's speed: when a joint is
 * still, a low cutoff removes landmark jitter; when it moves fast (a downswing), the cutoff
 * opens up so the filtered value does not lag behind. Uses real timestamps, so it is correct
 * for camera streams whose frame rate wobbles.
 */
import type { Landmark, PoseFrame, PoseTrack } from "../types";
import { LM } from "../types";

export interface OneEuroParams {
  /** Cutoff (Hz) when the signal is still. Lower = smoother at rest, more lag on slow moves. */
  minCutoff: number;
  /** How fast the cutoff grows with speed (per unit of speed). Higher = less lag on fast moves. */
  beta: number;
  /** Cutoff (Hz) for the speed estimate itself. */
  dCutoff: number;
}

function smoothingFactor(dtSeconds: number, cutoffHz: number): number {
  const tau = 1 / (2 * Math.PI * cutoffHz);
  return 1 / (1 + tau / dtSeconds);
}

export class OneEuroFilter {
  private prevValue: number | null = null;
  private prevDeriv = 0;
  private prevTime = 0;

  constructor(private readonly params: OneEuroParams) {}

  /**
   * Filter one sample.
   * @param value      raw value
   * @param tSeconds   timestamp in seconds (must increase; a repeated timestamp returns the last output)
   * @param speedScale multiplies the speed before it opens the cutoff. Pass 1/bodySize to make
   *                   `beta` independent of how large the person is in the frame.
   */
  filter(value: number, tSeconds: number, speedScale = 1): number {
    if (this.prevValue === null) {
      this.prevValue = value;
      this.prevTime = tSeconds;
      return value;
    }
    const dt = tSeconds - this.prevTime;
    if (dt <= 0) return this.prevValue;
    const rawDeriv = ((value - this.prevValue) / dt) * speedScale;
    const deriv = this.prevDeriv + smoothingFactor(dt, this.params.dCutoff) * (rawDeriv - this.prevDeriv);
    const cutoff = this.params.minCutoff + this.params.beta * Math.abs(deriv);
    const out = this.prevValue + smoothingFactor(dt, cutoff) * (value - this.prevValue);
    this.prevValue = out;
    this.prevDeriv = deriv;
    this.prevTime = tSeconds;
    return out;
  }

  reset(): void {
    this.prevValue = null;
    this.prevDeriv = 0;
  }
}

export interface PoseSmootherOptions {
  /** One-Euro parameters for image coordinates. Speed is measured in torso lengths per second. */
  image: OneEuroParams;
  /** One-Euro parameters for world coordinates. Speed is measured in torso lengths per second. */
  world: OneEuroParams;
  /** Repeat the last pose through detection gaps up to this long (ms). */
  holdMs: number;
  /** After a gap longer than this (ms), start the filters fresh instead of gliding from stale state. */
  resetAfterMs: number;
  /** Visibility multiplier for held frames, so confidence-weighted consumers trust them less. */
  heldVisibilityScale: number;
}

/**
 * Defaults chosen on the synthetic figure (filters/oneEuro.test.ts). With 3 px landmark noise on
 * a still pose the wrist's RMS error drops to 0.58 of raw (causal) / 0.51 (zero-phase); through
 * a 0.27 s downswing at 30 fps the smoothed hands are off by at most 0.45 (causal) / 0.22
 * (zero-phase) of one frame's travel. A lower beta smooths more but lags more: at beta 2 the
 * causal lag was 0.74 of a frame and it shaved 4° off a hip sway measured at impact. Speed is
 * normalised by torso length, so the same values work for a 160 px clip and a 4K video.
 */
export const DEFAULT_SMOOTHER_OPTIONS: PoseSmootherOptions = {
  image: { minCutoff: 1.0, beta: 8.0, dCutoff: 1.0 },
  world: { minCutoff: 1.0, beta: 8.0, dCutoff: 1.0 },
  holdMs: 200,
  resetAfterMs: 500,
  heldVisibilityScale: 0.5,
};

const N_LANDMARKS = 33;
const AXES = ["x", "y", "z"] as const;

/** Torso length of a landmark set, after scaling x by `sx` and y by `sy`. */
function torsoSize(points: Landmark[], sx: number, sy: number): number {
  const shx = (points[LM.LEFT_SHOULDER].x + points[LM.RIGHT_SHOULDER].x) / 2;
  const shy = (points[LM.LEFT_SHOULDER].y + points[LM.RIGHT_SHOULDER].y) / 2;
  const hpx = (points[LM.LEFT_HIP].x + points[LM.RIGHT_HIP].x) / 2;
  const hpy = (points[LM.LEFT_HIP].y + points[LM.RIGHT_HIP].y) / 2;
  return Math.hypot((shx - hpx) * sx, (shy - hpy) * sy);
}

/**
 * Filters every image and world coordinate of a stream of PoseFrames.
 * Push frames in time order; each call returns the smoothed frame for that timestamp.
 */
export class PoseSmoother {
  private readonly opts: PoseSmootherOptions;
  private readonly imgFilters: OneEuroFilter[];
  private readonly worldFilters: OneEuroFilter[];
  private last: PoseFrame | null = null;
  private lastOkT = -Infinity;

  /**
   * @param aspect width / height of the source frame. Image speed is measured in aspect-correct
   *               units so a horizontal and a vertical move of the same size open the filter equally.
   */
  constructor(options: Partial<PoseSmootherOptions> = {}, private readonly aspect = 1) {
    this.opts = { ...DEFAULT_SMOOTHER_OPTIONS, ...options };
    this.imgFilters = Array.from({ length: N_LANDMARKS * 3 }, () => new OneEuroFilter(this.opts.image));
    this.worldFilters = Array.from({ length: N_LANDMARKS * 3 }, () => new OneEuroFilter(this.opts.world));
  }

  reset(): void {
    for (const f of this.imgFilters) f.reset();
    for (const f of this.worldFilters) f.reset();
    this.last = null;
    this.lastOkT = -Infinity;
  }

  push(frame: PoseFrame): PoseFrame {
    if (!frame.ok) {
      const gap = frame.t - this.lastOkT;
      if (this.last && gap <= this.opts.holdMs) {
        const scale = this.opts.heldVisibilityScale;
        const fade = (l: Landmark): Landmark => ({ ...l, v: l.v * scale });
        return { t: frame.t, ok: true, img: this.last.img.map(fade), world: this.last.world.map(fade) };
      }
      return frame;
    }
    if (frame.t - this.lastOkT > this.opts.resetAfterMs) {
      for (const f of this.imgFilters) f.reset();
      for (const f of this.worldFilters) f.reset();
    }
    const tS = frame.t / 1000;
    const imgTorso = torsoSize(frame.img, this.aspect, 1);
    const worldTorso = torsoSize(frame.world, 1, 1);
    const imgScale = imgTorso > 1e-6 ? 1 / imgTorso : 1;
    const worldScale = worldTorso > 1e-6 ? 1 / worldTorso : 1;
    // Image x is in widths and y in heights; scaling x speed by the aspect puts both in heights.
    const imgAxisScale = [imgScale * this.aspect, imgScale, imgScale * this.aspect];
    const worldAxisScale = [worldScale, worldScale, worldScale];
    const img = frame.img.map((l, i) => this.filterPoint(this.imgFilters, i, l, tS, imgAxisScale));
    const world = frame.world.map((l, i) => this.filterPoint(this.worldFilters, i, l, tS, worldAxisScale));
    const out: PoseFrame = { t: frame.t, ok: true, img, world };
    this.last = out;
    this.lastOkT = frame.t;
    return out;
  }

  private filterPoint(filters: OneEuroFilter[], i: number, l: Landmark, tS: number, axisScale: number[]): Landmark {
    const out: Landmark = { x: 0, y: 0, z: 0, v: l.v };
    AXES.forEach((axis, k) => {
      out[axis] = filters[i * 3 + k].filter(l[axis], tS, axisScale[k]);
    });
    return out;
  }
}

function averageFrames(a: PoseFrame, b: PoseFrame): PoseFrame {
  if (!a.ok) return b;
  if (!b.ok) return a;
  const mix = (p: Landmark, q: Landmark): Landmark => ({
    x: (p.x + q.x) / 2,
    y: (p.y + q.y) / 2,
    z: (p.z + q.z) / 2,
    v: Math.min(p.v, q.v),
  });
  return { t: a.t, ok: true, img: a.img.map((p, i) => mix(p, b.img[i])), world: a.world.map((p, i) => mix(p, b.world[i])) };
}

/**
 * Smooth a whole recorded track (returns a new track; the input is not modified).
 *
 * 'zero-phase' (default, for recorded clips) runs the filter forward and backward in time and
 * averages the two: each pass lags in opposite directions, so the lag cancels and a position
 * measured at impact is where the body really was, not where it was a frame earlier.
 * 'causal' is the single forward pass a live camera has to use.
 */
export function smoothTrack(
  track: PoseTrack,
  options: Partial<PoseSmootherOptions> = {},
  mode: "zero-phase" | "causal" = "zero-phase",
): PoseTrack {
  const aspect = track.width / track.height;
  const forward = new PoseSmoother(options, aspect);
  const fwd = track.frames.map((f) => forward.push(f));
  if (mode === "causal") return { ...track, frames: fwd };
  const backward = new PoseSmoother(options, aspect);
  const bwd: PoseFrame[] = new Array(track.frames.length);
  for (let i = track.frames.length - 1; i >= 0; i--) {
    const f = track.frames[i];
    // Negated timestamps run forward for the reversed pass.
    bwd[i] = { ...backward.push({ ...f, t: -f.t }), t: f.t };
  }
  return { ...track, frames: fwd.map((f, i) => averageFrames(f, bwd[i])) };
}
