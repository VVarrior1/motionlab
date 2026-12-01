/** Conversion from MediaPipe's result objects to the engine's PoseFrame. */
import type { Landmark, PoseFrame } from "../engine/types";

/** Structural subset of MediaPipe's NormalizedLandmark / Landmark that the conversion reads. */
export interface RawLandmark {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface RawPoseResult {
  landmarks: RawLandmark[][];
  worldLandmarks: RawLandmark[][];
}

const N_LANDMARKS = 33;
const ZERO: Landmark = { x: 0, y: 0, z: 0, v: 0 };

/** An empty frame at time t (no person found), shaped as the engine expects. */
export function emptyFrame(t: number): PoseFrame {
  const zeros = () => Array.from({ length: N_LANDMARKS }, () => ({ ...ZERO }));
  return { t, img: zeros(), world: zeros(), ok: false };
}

/**
 * The first detected pose as a PoseFrame. World landmarks carry the image landmark's visibility,
 * as the engine's contract specifies (MediaPipe reports it on both, but the image one is the
 * score the drawing and quality checks are tuned on).
 */
export function toPoseFrame(result: RawPoseResult, t: number): PoseFrame {
  const img = result.landmarks[0];
  const world = result.worldLandmarks[0];
  if (!img || !world || img.length < N_LANDMARKS || world.length < N_LANDMARKS) return emptyFrame(t);
  const imgOut = img.slice(0, N_LANDMARKS).map((l) => ({ x: l.x, y: l.y, z: l.z, v: l.visibility ?? 0 }));
  const worldOut = world.slice(0, N_LANDMARKS).map((l, i) => ({ x: l.x, y: l.y, z: l.z, v: imgOut[i].v }));
  return { t, img: imgOut, world: worldOut, ok: true };
}
