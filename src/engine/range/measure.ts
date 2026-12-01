/** Evaluate a movement's joint angle and trunk lean on one frame. */
import { LM, type PoseFrame } from "../types";
import { RAD_TO_DEG, jointAngle2D, jointAngle3D, midPixels } from "../geometry";
import type { AngleSpec, Side } from "./movements";

/** Landmarks whose visibility is below this are not measured (MediaPipe's own drawing default). */
export const MIN_ANGLE_VISIBILITY = 0.5;

/**
 * The clinical angle (deg) for one side, or null when the frame has no pose or any of the three
 * landmarks is poorly visible (e.g. the far arm when standing side-on).
 */
export function measureAngle(frame: PoseFrame, spec: AngleSpec, side: Side, width: number, height: number): number | null {
  if (!frame.ok) return null;
  const [a, b, c] = spec.points[side];
  if (Math.min(frame.img[a].v, frame.img[b].v, frame.img[c].v) < MIN_ANGLE_VISIBILITY) return null;
  const raw = spec.space === "2d"
    ? jointAngle2D(frame.img[a], frame.img[b], frame.img[c], width, height)
    : jointAngle3D(frame.world[a], frame.world[b], frame.world[c]);
  if (!Number.isFinite(raw)) return null;
  switch (spec.transform) {
    case "angle":
      return raw;
    case "180-minus":
      return 180 - raw;
    case "minus-90":
      return raw - 90;
  }
}

/**
 * Signed image-plane lean of the trunk (hip midpoint -> shoulder midpoint) from vertical (deg),
 * positive toward image right. Only changes of it are used, so a tilted camera cancels out.
 */
export function trunkLean(frame: PoseFrame, width: number, height: number): number | null {
  if (!frame.ok) return null;
  const hip = midPixels(frame.img[LM.LEFT_HIP], frame.img[LM.RIGHT_HIP], width, height);
  const sh = midPixels(frame.img[LM.LEFT_SHOULDER], frame.img[LM.RIGHT_SHOULDER], width, height);
  return Math.atan2(sh.x - hip.x, hip.y - sh.y) * RAD_TO_DEG;
}
