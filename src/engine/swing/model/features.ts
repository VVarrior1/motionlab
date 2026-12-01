import type { Landmark, PoseTrack } from "../../types";
import { LM } from "../../types";

/**
 * Per-frame model input, computed from pose landmarks only.
 *
 * This is a line-for-line port of ml/features.py (the training-time definition). The parity
 * test in model.test.ts checks both produce the same numbers on real GolfDB clips; change
 * both together. See ml/features.py for the feature layout.
 */

/** Nose, shoulders, elbows, wrists, index fingers, hips, knees, ankles. */
export const JOINTS: readonly number[] = [
  LM.NOSE, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST,
  LM.RIGHT_WRIST, LM.LEFT_INDEX, LM.RIGHT_INDEX, LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE,
  LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
];
export const NUM_FEATURES = 125;

const J = JOINTS.length;
const POS = 2 * J + 2; // joint positions + hip centre
const VEL_CLIP = 8;
const MIN_SCALE = 1e-3;

/** Feature matrix, frame-major: value of feature f at frame t is data[t * NUM_FEATURES + f]. */
export interface FeatureMatrix {
  frames: number;
  data: Float32Array;
}

/**
 * For every frame, the nearest detected frames before and after it, so missing frames can be
 * interpolated (numpy.interp semantics: hold the first/last detection at the ends).
 */
function interpolationPlan(ok: boolean[]): { prev: Int32Array; next: Int32Array } {
  const T = ok.length;
  const prev = new Int32Array(T).fill(-1);
  const next = new Int32Array(T).fill(-1);
  let last = -1;
  for (let t = 0; t < T; t++) {
    if (ok[t]) last = t;
    prev[t] = last;
  }
  last = -1;
  for (let t = T - 1; t >= 0; t--) {
    if (ok[t]) last = t;
    next[t] = last;
  }
  return { prev, next };
}

/** Landmark field of frame t after filling missing detections. */
function filled(
  get: (t: number) => Landmark[],
  ok: boolean[],
  plan: { prev: Int32Array; next: Int32Array },
  t: number,
  j: number,
  key: keyof Landmark,
): number {
  if (ok[t]) return get(t)[j][key];
  const a = plan.prev[t];
  const b = plan.next[t];
  if (a < 0 && b < 0) return get(t)[j][key];
  if (a < 0) return get(b)[j][key];
  if (b < 0) return get(a)[j][key];
  const w = (t - a) / (b - a);
  return get(a)[j][key] * (1 - w) + get(b)[j][key] * w;
}

function median(values: Float64Array): number {
  const s = Float64Array.from(values).sort();
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

export function computeFeatures(track: PoseTrack): FeatureMatrix {
  const T = track.frames.length;
  const out = new Float32Array(T * NUM_FEATURES);
  if (T === 0) return { frames: 0, data: out };

  const ok = track.frames.map((f) => f.ok);
  const plan = interpolationPlan(ok);
  const img = (t: number) => track.frames[t].img;
  const world = (t: number) => track.frames[t].world;
  // Express x in frame heights so x and y share a unit on non-square video.
  const aspect = track.width / track.height;

  const imgX = (t: number, j: number) => filled(img, ok, plan, t, j, "x") * aspect;
  const imgY = (t: number, j: number) => filled(img, ok, plan, t, j, "y");

  const hipX = new Float64Array(T);
  const hipY = new Float64Array(T);
  const torso = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    hipX[t] = 0.5 * (imgX(t, LM.LEFT_HIP) + imgX(t, LM.RIGHT_HIP));
    hipY[t] = 0.5 * (imgY(t, LM.LEFT_HIP) + imgY(t, LM.RIGHT_HIP));
    const sx = 0.5 * (imgX(t, LM.LEFT_SHOULDER) + imgX(t, LM.RIGHT_SHOULDER));
    const sy = 0.5 * (imgY(t, LM.LEFT_SHOULDER) + imgY(t, LM.RIGHT_SHOULDER));
    torso[t] = Math.hypot(sx - hipX[t], sy - hipY[t]);
  }
  const scale = Math.max(median(torso), MIN_SCALE);
  const hipMedX = median(hipX);
  const hipMedY = median(hipY);

  // Positions (features 0..31), kept in float64 until the velocity step.
  const pos = new Float64Array(T * POS);
  for (let t = 0; t < T; t++) {
    const row = t * POS;
    for (let k = 0; k < J; k++) {
      pos[row + 2 * k] = (imgX(t, JOINTS[k]) - hipX[t]) / scale;
      pos[row + 2 * k + 1] = (imgY(t, JOINTS[k]) - hipY[t]) / scale;
    }
    pos[row + 2 * J] = (hipX[t] - hipMedX) / scale;
    pos[row + 2 * J + 1] = (hipY[t] - hipMedY) / scale;
  }

  // Speed scale: nearest-rank 90th percentile of mean wrist speed, making velocities
  // independent of frame rate and swing tempo.
  const wrists = [JOINTS.indexOf(LM.LEFT_WRIST), JOINTS.indexOf(LM.RIGHT_WRIST)];
  let vscale = 0;
  if (T >= 2) {
    const sp = new Float64Array(T - 1);
    for (let t = 1; t < T; t++) {
      let s = 0;
      for (const k of wrists) {
        const dx = pos[t * POS + 2 * k] - pos[(t - 1) * POS + 2 * k];
        const dy = pos[t * POS + 2 * k + 1] - pos[(t - 1) * POS + 2 * k + 1];
        s += Math.sqrt(dx * dx + dy * dy);
      }
      sp[t - 1] = s / wrists.length;
    }
    sp.sort();
    vscale = sp[Math.floor(0.9 * (sp.length - 1))];
  }
  const vdiv = Math.max(vscale, 1e-6);

  for (let t = 0; t < T; t++) {
    const o = t * NUM_FEATURES;
    for (let f = 0; f < POS; f++) {
      out[o + f] = pos[t * POS + f];
      const v = t === 0 ? 0 : (pos[t * POS + f] - pos[(t - 1) * POS + f]) / vdiv;
      out[o + POS + f] = Math.min(VEL_CLIP, Math.max(-VEL_CLIP, v));
    }
    let w = o + 2 * POS;
    for (const j of JOINTS) {
      out[w++] = filled(world, ok, plan, t, j, "x");
      out[w++] = filled(world, ok, plan, t, j, "y");
      out[w++] = filled(world, ok, plan, t, j, "z");
    }
    for (const j of JOINTS) out[w++] = filled(img, ok, plan, t, j, "v");
    out[w] = ok[t] ? 1 : 0;
  }
  return { frames: T, data: out };
}
