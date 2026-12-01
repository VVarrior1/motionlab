/**
 * Small vector helpers and the body measurements every other module is built from.
 *
 * Two coordinate spaces exist (see types.ts):
 * - image: normalised 0..1 per axis. Anything that measures an angle or a distance in the image
 *   first converts to pixels with the track's width and height, otherwise a 16:9 frame would
 *   squash every angle.
 * - world: metres, hip-centred, x right, y DOWN, z away from the camera.
 */
import { LM, type Landmark, type PoseFrame } from "./types";

export interface Vec2 {
  x: number;
  y: number;
}

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export const RAD_TO_DEG = 180 / Math.PI;
export const DEG_TO_RAD = Math.PI / 180;

export function sub3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

export function add3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

export function scale3(a: Vec3, s: number): Vec3 {
  return { x: a.x * s, y: a.y * s, z: a.z * s };
}

export function dot3(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function cross3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x };
}

export function norm3(a: Vec3): number {
  return Math.hypot(a.x, a.y, a.z);
}

export function normalize3(a: Vec3): Vec3 {
  const n = norm3(a);
  return n === 0 ? { x: 0, y: 0, z: 0 } : scale3(a, 1 / n);
}

export function dist3(a: Vec3, b: Vec3): number {
  return norm3(sub3(a, b));
}

export function mid3(a: Vec3, b: Vec3): Vec3 {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 };
}

export function dist2(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Wrap an angle in degrees to (-180, 180]. */
export function wrapDeg(a: number): number {
  let r = ((a + 180) % 360 + 360) % 360 - 180;
  if (r === -180) r = 180;
  return r;
}

/** Image landmark in pixels, so x and y share a unit. */
export function toPixels(lm: Landmark, width: number, height: number): Vec2 {
  return { x: lm.x * width, y: lm.y * height };
}

/** Pixel position of the midpoint of two image landmarks. */
export function midPixels(a: Landmark, b: Landmark, width: number, height: number): Vec2 {
  return { x: ((a.x + b.x) / 2) * width, y: ((a.y + b.y) / 2) * height };
}

function angleBetween2(u: Vec2, v: Vec2): number {
  const nu = Math.hypot(u.x, u.y);
  const nv = Math.hypot(v.x, v.y);
  if (nu === 0 || nv === 0) return Number.NaN;
  const c = (u.x * v.x + u.y * v.y) / (nu * nv);
  return Math.acos(Math.min(1, Math.max(-1, c))) * RAD_TO_DEG;
}

function angleBetween3(u: Vec3, v: Vec3): number {
  const nu = norm3(u);
  const nv = norm3(v);
  if (nu === 0 || nv === 0) return Number.NaN;
  return Math.acos(Math.min(1, Math.max(-1, dot3(u, v) / (nu * nv)))) * RAD_TO_DEG;
}

/** Angle at B (degrees, 0..180) of the image-plane triangle A-B-C, aspect-correct. */
export function jointAngle2D(a: Landmark, b: Landmark, c: Landmark, width: number, height: number): number {
  const pa = toPixels(a, width, height);
  const pb = toPixels(b, width, height);
  const pc = toPixels(c, width, height);
  return angleBetween2({ x: pa.x - pb.x, y: pa.y - pb.y }, { x: pc.x - pb.x, y: pc.y - pb.y });
}

/** Angle at B (degrees, 0..180) of A-B-C in world space. Independent of camera orientation. */
export function jointAngle3D(a: Vec3, b: Vec3, c: Vec3): number {
  return angleBetween3(sub3(a, b), sub3(c, b));
}

/**
 * Signed image-plane inclination of the segment from `from` to `to`, in degrees from straight up.
 * 0 = `to` directly above `from`; positive = leaning toward image right; ±180 = straight down.
 */
export function inclination2D(from: Landmark, to: Landmark, width: number, height: number): number {
  const dx = (to.x - from.x) * width;
  const dyUp = (from.y - to.y) * height;
  return Math.atan2(dx, dyUp) * RAD_TO_DEG;
}

/**
 * Unsigned world-space angle (degrees, 0..180) between the segment `from` -> `to` and straight up.
 * Assumes a roughly level camera: MediaPipe's world axes follow the camera, not gravity.
 */
export function inclination3D(from: Vec3, to: Vec3): number {
  return angleBetween3(sub3(to, from), { x: 0, y: -1, z: 0 });
}

/**
 * Direction (degrees, (-180, 180]) of the horizontal projection of the line from `a` to `b`,
 * measured in the world x-z plane. 0 = the line points along +x (image right, parallel to the
 * sensor); ±90 = the line points straight into or out of the scene. The difference between two
 * frames is the rotation of that body line about the vertical axis.
 */
export function lineYaw(a: Vec3, b: Vec3): number {
  return Math.atan2(b.z - a.z, b.x - a.x) * RAD_TO_DEG;
}

/** Rotation of the shoulder line (left -> right shoulder) about vertical, see lineYaw. */
export function shoulderYaw(frame: PoseFrame): number {
  return lineYaw(frame.world[LM.LEFT_SHOULDER], frame.world[LM.RIGHT_SHOULDER]);
}

/** Rotation of the hip line (left -> right hip) about vertical, see lineYaw. */
export function hipYaw(frame: PoseFrame): number {
  return lineYaw(frame.world[LM.LEFT_HIP], frame.world[LM.RIGHT_HIP]);
}

export function shoulderMidWorld(frame: PoseFrame): Vec3 {
  return mid3(frame.world[LM.LEFT_SHOULDER], frame.world[LM.RIGHT_SHOULDER]);
}

export function hipMidWorld(frame: PoseFrame): Vec3 {
  return mid3(frame.world[LM.LEFT_HIP], frame.world[LM.RIGHT_HIP]);
}

export function shoulderMidPixels(frame: PoseFrame, width: number, height: number): Vec2 {
  return midPixels(frame.img[LM.LEFT_SHOULDER], frame.img[LM.RIGHT_SHOULDER], width, height);
}

export function hipMidPixels(frame: PoseFrame, width: number, height: number): Vec2 {
  return midPixels(frame.img[LM.LEFT_HIP], frame.img[LM.RIGHT_HIP], width, height);
}

/** Shoulder-midpoint to hip-midpoint distance in metres (world). */
export function torsoLengthWorld(frame: PoseFrame): number {
  return dist3(shoulderMidWorld(frame), hipMidWorld(frame));
}

/** Shoulder-midpoint to hip-midpoint distance in pixels (image). */
export function torsoLengthPixels(frame: PoseFrame, width: number, height: number): number {
  return dist2(shoulderMidPixels(frame, width, height), hipMidPixels(frame, width, height));
}

/** Shoulder-to-shoulder distance in metres (world). */
export function shoulderWidthWorld(frame: PoseFrame): number {
  return dist3(frame.world[LM.LEFT_SHOULDER], frame.world[LM.RIGHT_SHOULDER]);
}

/** Shoulder-to-shoulder distance in pixels (image). Foreshortened when the body is side-on. */
export function shoulderWidthPixels(frame: PoseFrame, width: number, height: number): number {
  return dist2(
    toPixels(frame.img[LM.LEFT_SHOULDER], width, height),
    toPixels(frame.img[LM.RIGHT_SHOULDER], width, height),
  );
}

/** Landmarks used to relate image and world scale: the trunk and limbs, not the face. */
const SCALE_LANDMARKS: readonly number[] = [
  LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_WRIST,
  LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
];

/**
 * Pixels per world metre for this frame, from a least-squares weak-perspective fit
 * image_px ≈ s · (world_x, world_y) + t over the trunk and limb landmarks.
 *
 * Why not just divide two lengths: a single segment is foreshortened whenever it points at
 * the camera (the torso when bent over face-on, the shoulders when side-on). The fit uses every
 * landmark, and the world coordinates carry the depth the image loses, so the scale holds in
 * both golf camera views. Returns NaN when the frame has no usable spread.
 */
export function pixelsPerMetre(frame: PoseFrame, width: number, height: number): number {
  const n = SCALE_LANDMARKS.length;
  let mix = 0, miy = 0, mwx = 0, mwy = 0;
  for (const i of SCALE_LANDMARKS) {
    mix += frame.img[i].x * width;
    miy += frame.img[i].y * height;
    mwx += frame.world[i].x;
    mwy += frame.world[i].y;
  }
  mix /= n; miy /= n; mwx /= n; mwy /= n;
  let num = 0, den = 0;
  for (const i of SCALE_LANDMARKS) {
    const wx = frame.world[i].x - mwx;
    const wy = frame.world[i].y - mwy;
    num += (frame.img[i].x * width - mix) * wx + (frame.img[i].y * height - miy) * wy;
    den += wx * wx + wy * wy;
  }
  return den > 1e-9 ? num / den : Number.NaN;
}

/** Mean visibility of a set of landmarks in one frame (0 when the frame has no pose). */
export function meanVisibility(frame: PoseFrame, indices: readonly number[]): number {
  if (!frame.ok || indices.length === 0) return 0;
  let s = 0;
  for (const i of indices) s += frame.img[i].v;
  return s / indices.length;
}
