/**
 * A kinematic stick figure that renders known joint angles into MediaPipe-shaped PoseFrames,
 * so the engine's maths can be tested against ground truth instead of eyeballed.
 *
 * The body is posed in its own frame (l = person's left, u = up, f = forward), then turned to
 * face the camera at `facing` degrees, placed in a scene with the ground at y = 0, and viewed by
 * a camera on the -z side looking toward +z. World output follows MediaPipe: metres, origin at
 * the hip midpoint, x right, y down, z away from the camera.
 */
import type { Landmark, PoseFrame, PoseTrack, SwingEvents } from "../types";
import { LM } from "../types";
import { DEG_TO_RAD, add3, cross3, dot3, normalize3, scale3, sub3, type Vec3 } from "../geometry";

export interface ArmPose {
  /** Angle (deg) between the upper arm and the trunk's down axis. 0 = hanging. */
  elevation: number;
  /** Direction the arm is raised in (deg): 0 = out to the side, 90 = forward, 180 = across the body. */
  plane: number;
  /** Elbow flexion (deg): 0 = straight. */
  elbowFlexion: number;
}

export interface LegPose {
  hipFlexion: number;
  /** Positive = leg out to its own side. */
  hipAbduction: number;
  kneeFlexion: number;
}

/** Displacement in the body's facing frame, metres. */
export interface BodyShift {
  left: number;
  up: number;
  forward: number;
}

export interface BodyPose {
  /** Rotation of the whole body about vertical (deg). 0 = facing the camera, 90 = facing image right. */
  facing: number;
  /** Pelvis rotation about vertical relative to `facing` (deg). Positive turns the front toward the person's left. */
  pelvisTurn: number;
  /** Thorax rotation about the (possibly bent) spine relative to `facing` (deg). Same sign as pelvisTurn. */
  thoraxTurn: number;
  /** Forward bend of the trunk from the hips (deg). */
  trunkBend: number;
  /** Sideways bend of the trunk (deg). Positive = toward the person's left. */
  trunkSideBend: number;
  pelvisShift: BodyShift;
  /** Extra head displacement on top of where the trunk carries it. */
  headShift: BodyShift;
  arms: { left: ArmPose; right: ArmPose };
  legs: { left: LegPose; right: LegPose };
}

/** Segment lengths (m) of the figure: an adult of roughly 1.75 m. */
export const BODY = {
  hipWidth: 0.26,
  torso: 0.52,
  shoulderWidth: 0.38,
  neckToHead: 0.24,
  upperArm: 0.3,
  forearm: 0.27,
  thigh: 0.46,
  shin: 0.44,
  ankleHeight: 0.08,
} as const;

const ZERO_SHIFT: BodyShift = { left: 0, up: 0, forward: 0 };

export function neutralPose(): BodyPose {
  const arm: ArmPose = { elevation: 0, plane: 0, elbowFlexion: 0 };
  const leg: LegPose = { hipFlexion: 0, hipAbduction: 0, kneeFlexion: 0 };
  return {
    facing: 0,
    pelvisTurn: 0,
    thoraxTurn: 0,
    trunkBend: 0,
    trunkSideBend: 0,
    pelvisShift: { ...ZERO_SHIFT },
    headShift: { ...ZERO_SHIFT },
    arms: { left: { ...arm }, right: { ...arm } },
    legs: { left: { ...leg }, right: { ...leg } },
  };
}

/** Rodrigues rotation of v about unit axis a by `deg` (right-hand rule). */
function rotate(v: Vec3, a: Vec3, deg: number): Vec3 {
  const th = deg * DEG_TO_RAD;
  const c = Math.cos(th);
  const s = Math.sin(th);
  return add3(add3(scale3(v, c), scale3(cross3(a, v), s)), scale3(a, dot3(a, v) * (1 - c)));
}

interface Basis {
  l: Vec3;
  u: Vec3;
  f: Vec3;
}

// Local body coordinates are (l, u, f) = (x, y, z), a right-handed set, so u × f = l etc.
const L0: Vec3 = { x: 1, y: 0, z: 0 };
const U0: Vec3 = { x: 0, y: 1, z: 0 };
const F0: Vec3 = { x: 0, y: 0, z: 1 };

function mapBasis(b: Basis, fn: (v: Vec3) => Vec3): Basis {
  return { l: fn(b.l), u: fn(b.u), f: fn(b.f) };
}

/** Turn about the spine first, then side bend, then forward bend: the golf "turn around a tilted spine". */
function trunkBasis(turn: number, sideBend: number, bend: number): Basis {
  const turned = mapBasis({ l: L0, u: U0, f: F0 }, (v) => rotate(v, U0, turn));
  const sided = mapBasis(turned, (v) => rotate(v, F0, -sideBend));
  return mapBasis(sided, (v) => rotate(v, L0, bend));
}

function lin(...terms: [Vec3, number][]): Vec3 {
  let out: Vec3 = { x: 0, y: 0, z: 0 };
  for (const [v, k] of terms) out = add3(out, scale3(v, k));
  return out;
}

function shiftVec(s: BodyShift): Vec3 {
  return lin([L0, s.left], [U0, s.up], [F0, s.forward]);
}

/** Unit vector `toward` made perpendicular to `d`; falls back to `fallback` when they are parallel. */
function perpendicularTo(d: Vec3, toward: Vec3, fallback: Vec3): Vec3 {
  const p = sub3(toward, scale3(d, dot3(toward, d)));
  const n = Math.hypot(p.x, p.y, p.z);
  if (n > 1e-6) return scale3(p, 1 / n);
  return normalize3(sub3(fallback, scale3(d, dot3(fallback, d))));
}

/** Positions of all 33 landmarks in local body coordinates (l, u, f), hip midpoint at the origin. */
function localSkeleton(pose: BodyPose): Vec3[] {
  const p: Vec3[] = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));
  const pelvis = trunkBasis(pose.pelvisTurn, 0, 0);
  const thorax = trunkBasis(pose.thoraxTurn, pose.trunkSideBend, pose.trunkBend);
  // The head keeps facing forward (toward the ball in golf) while the shoulders turn under it.
  const head = trunkBasis(0, pose.trunkSideBend, pose.trunkBend);

  const hipMid = shiftVec(pose.pelvisShift);
  p[LM.LEFT_HIP] = add3(hipMid, scale3(pelvis.l, BODY.hipWidth / 2));
  p[LM.RIGHT_HIP] = add3(hipMid, scale3(pelvis.l, -BODY.hipWidth / 2));
  const shoulderMid = add3(hipMid, scale3(thorax.u, BODY.torso));
  p[LM.LEFT_SHOULDER] = add3(shoulderMid, scale3(thorax.l, BODY.shoulderWidth / 2));
  p[LM.RIGHT_SHOULDER] = add3(shoulderMid, scale3(thorax.l, -BODY.shoulderWidth / 2));

  const hc = add3(add3(shoulderMid, scale3(head.u, BODY.neckToHead)), shiftVec(pose.headShift));
  const face = (l: number, u: number, f: number) => lin([hc, 1], [head.l, l], [head.u, u], [head.f, f]);
  p[LM.NOSE] = face(0, 0, 0.1);
  p[LM.LEFT_EYE_INNER] = face(0.015, 0.03, 0.085);
  p[LM.LEFT_EYE] = face(0.032, 0.03, 0.08);
  p[LM.LEFT_EYE_OUTER] = face(0.048, 0.03, 0.075);
  p[LM.RIGHT_EYE_INNER] = face(-0.015, 0.03, 0.085);
  p[LM.RIGHT_EYE] = face(-0.032, 0.03, 0.08);
  p[LM.RIGHT_EYE_OUTER] = face(-0.048, 0.03, 0.075);
  p[LM.LEFT_EAR] = face(0.075, 0.01, 0);
  p[LM.RIGHT_EAR] = face(-0.075, 0.01, 0);
  p[LM.MOUTH_LEFT] = face(0.025, -0.04, 0.085);
  p[LM.MOUTH_RIGHT] = face(-0.025, -0.04, 0.085);

  for (const side of ["left", "right"] as const) {
    const sgn = side === "left" ? 1 : -1;
    const arm = pose.arms[side];
    const out = scale3(thorax.l, sgn);
    const horiz = lin([out, Math.cos(arm.plane * DEG_TO_RAD)], [thorax.f, Math.sin(arm.plane * DEG_TO_RAD)]);
    const e = arm.elevation * DEG_TO_RAD;
    const upper = normalize3(lin([thorax.u, -Math.cos(e)], [horiz, Math.sin(e)]));
    const sh = side === "left" ? p[LM.LEFT_SHOULDER] : p[LM.RIGHT_SHOULDER];
    const elbow = add3(sh, scale3(upper, BODY.upperArm));
    // The forearm folds toward the front of the body (a biceps curl), or upward if the arm points forward.
    const bend = perpendicularTo(upper, thorax.f, thorax.u);
    const k = arm.elbowFlexion * DEG_TO_RAD;
    const fore = normalize3(lin([upper, Math.cos(k)], [bend, Math.sin(k)]));
    const wrist = add3(elbow, scale3(fore, BODY.forearm));
    const across = normalize3(cross3(fore, bend));
    const hand = (along: number, sideways: number) => lin([wrist, 1], [fore, along], [across, sideways * sgn]);
    if (side === "left") {
      p[LM.LEFT_ELBOW] = elbow;
      p[LM.LEFT_WRIST] = wrist;
      p[LM.LEFT_PINKY] = hand(0.08, 0.025);
      p[LM.LEFT_INDEX] = hand(0.09, -0.015);
      p[LM.LEFT_THUMB] = hand(0.05, -0.035);
    } else {
      p[LM.RIGHT_ELBOW] = elbow;
      p[LM.RIGHT_WRIST] = wrist;
      p[LM.RIGHT_PINKY] = hand(0.08, 0.025);
      p[LM.RIGHT_INDEX] = hand(0.09, -0.015);
      p[LM.RIGHT_THUMB] = hand(0.05, -0.035);
    }
  }

  // Legs keep the facing direction (feet stay planted while the pelvis turns above them).
  for (const side of ["left", "right"] as const) {
    const sgn = side === "left" ? 1 : -1;
    const leg = pose.legs[side];
    const hip = side === "left" ? p[LM.LEFT_HIP] : p[LM.RIGHT_HIP];
    const fl = leg.hipFlexion * DEG_TO_RAD;
    const ab = leg.hipAbduction * DEG_TO_RAD;
    const flexed = lin([U0, -Math.cos(fl)], [F0, Math.sin(fl)]);
    const thighDir = normalize3(lin([flexed, Math.cos(ab)], [L0, sgn * Math.sin(ab)]));
    const knee = add3(hip, scale3(thighDir, BODY.thigh));
    const back = perpendicularTo(thighDir, scale3(F0, -1), U0);
    const kf = leg.kneeFlexion * DEG_TO_RAD;
    const shinDir = normalize3(lin([thighDir, Math.cos(kf)], [back, Math.sin(kf)]));
    const ankle = add3(knee, scale3(shinDir, BODY.shin));
    const heel = lin([ankle, 1], [U0, -0.06], [F0, -0.05]);
    const toe = lin([ankle, 1], [U0, -BODY.ankleHeight], [F0, 0.15]);
    if (side === "left") {
      p[LM.LEFT_KNEE] = knee;
      p[LM.LEFT_ANKLE] = ankle;
      p[LM.LEFT_HEEL] = heel;
      p[LM.LEFT_FOOT_INDEX] = toe;
    } else {
      p[LM.RIGHT_KNEE] = knee;
      p[LM.RIGHT_ANKLE] = ankle;
      p[LM.RIGHT_HEEL] = heel;
      p[LM.RIGHT_FOOT_INDEX] = toe;
    }
  }
  return p;
}

export interface SynthCamera {
  width: number;
  height: number;
  /** 'orthographic' keeps image-plane angles exact; 'perspective' is a pinhole camera. */
  projection: "orthographic" | "perspective";
  /** Camera distance from the body (m). */
  distance: number;
  /** Image scale at the body's depth, as a fraction of frame height per metre. */
  heightPerMetre: number;
}

export const DEFAULT_CAMERA: SynthCamera = {
  width: 1280,
  height: 720,
  projection: "orthographic",
  distance: 4,
  heightPerMetre: 0.4,
};

/** Noiseless scene positions (metres, x right, y down, z away, ground at y = 0) of one pose. */
export function scenePoints(pose: BodyPose): Vec3[] {
  const local = localSkeleton(pose);
  const th = pose.facing * DEG_TO_RAD;
  // Facing 0 = forward is -z (toward the camera) and left is +x; facing 90 turns forward to +x.
  const Lw: Vec3 = { x: Math.cos(th), y: 0, z: Math.sin(th) };
  const Uw: Vec3 = { x: 0, y: -1, z: 0 };
  const Fw: Vec3 = { x: Math.sin(th), y: 0, z: -Math.cos(th) };
  const world = local.map((v) => lin([Lw, v.x], [Uw, v.y], [Fw, v.z]));
  const lowest = Math.max(...[LM.LEFT_HEEL, LM.RIGHT_HEEL, LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX].map((i) => world[i].y));
  return world.map((v) => ({ x: v.x, y: v.y - lowest, z: v.z }));
}

export interface NoiseOptions {
  /** Gaussian noise on image coordinates, standard deviation in pixels. */
  imagePx: number;
  /** Gaussian noise on world coordinates, standard deviation in metres. */
  worldM: number;
}

/** Deterministic PRNG (mulberry32) so noisy tests are reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal sample (Box-Muller). */
export function gaussian(rng: () => number): number {
  const u = Math.max(rng(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

/** Render one pose to image and world landmarks. */
export function renderPose(
  pose: BodyPose,
  t: number,
  camera: SynthCamera = DEFAULT_CAMERA,
  noise: NoiseOptions = { imagePx: 0, worldM: 0 },
  rng: () => number = Math.random,
  visibility: (index: number) => number = () => 0.98,
): PoseFrame {
  const scene = scenePoints(pose);
  const hipMid = scale3(add3(scene[LM.LEFT_HIP], scene[LM.RIGHT_HIP]), 0.5);
  const pxPerM = camera.heightPerMetre * camera.height;
  // A fixed camera looks along +z from in front of the scene origin at chest height, so a body
  // that shifts (hip sway) moves in the image.
  const camY = -1.0;
  const camZ = -camera.distance;
  const img: Landmark[] = scene.map((s, i) => {
    const depth = camera.projection === "perspective" ? s.z - camZ : camera.distance;
    const k = (pxPerM * camera.distance) / depth;
    const u = camera.width / 2 + k * s.x + gaussian(rng) * noise.imagePx;
    const v = camera.height * 0.5 + k * (s.y - camY) + gaussian(rng) * noise.imagePx;
    return { x: u / camera.width, y: v / camera.height, z: ((s.z - hipMid.z) * pxPerM) / camera.width, v: visibility(i) };
  });
  const world: Landmark[] = scene.map((s, i) => ({
    x: s.x - hipMid.x + gaussian(rng) * noise.worldM,
    y: s.y - hipMid.y + gaussian(rng) * noise.worldM,
    z: s.z - hipMid.z + gaussian(rng) * noise.worldM,
    v: visibility(i),
  }));
  return { t, ok: true, img, world };
}

export interface SynthTrackOptions {
  fps: number;
  durationS: number;
  camera?: Partial<SynthCamera>;
  noise?: Partial<NoiseOptions>;
  /** Probability that a frame has no detection (ok = false, all zeros). */
  dropout?: number;
  seed?: number;
  visibility?: (index: number) => number;
}

const EMPTY_LANDMARKS = (): Landmark[] => Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, v: 0 }));

/** Sample `poseAt(tSeconds)` at a fixed rate into a PoseTrack. */
export function synthTrack(poseAt: (tS: number) => BodyPose, opts: SynthTrackOptions): PoseTrack {
  const camera = { ...DEFAULT_CAMERA, ...opts.camera };
  const noise = { imagePx: 0, worldM: 0, ...opts.noise };
  const rng = mulberry32(opts.seed ?? 1);
  const n = Math.round(opts.durationS * opts.fps);
  const frames: PoseFrame[] = [];
  for (let i = 0; i < n; i++) {
    const tS = i / opts.fps;
    if (opts.dropout && rng() < opts.dropout) {
      frames.push({ t: tS * 1000, ok: false, img: EMPTY_LANDMARKS(), world: EMPTY_LANDMARKS() });
      continue;
    }
    frames.push(renderPose(poseAt(tS), tS * 1000, camera, noise, rng, opts.visibility));
  }
  return { fps: opts.fps, width: camera.width, height: camera.height, frames };
}

// ---------------------------------------------------------------------------------------------
// Pose interpolation

type NumericPath = (pose: BodyPose) => number;
type Setter = (pose: BodyPose, v: number) => void;

const FIELDS: [NumericPath, Setter][] = (() => {
  const f: [NumericPath, Setter][] = [
    [(p) => p.facing, (p, v) => { p.facing = v; }],
    [(p) => p.pelvisTurn, (p, v) => { p.pelvisTurn = v; }],
    [(p) => p.thoraxTurn, (p, v) => { p.thoraxTurn = v; }],
    [(p) => p.trunkBend, (p, v) => { p.trunkBend = v; }],
    [(p) => p.trunkSideBend, (p, v) => { p.trunkSideBend = v; }],
  ];
  for (const key of ["pelvisShift", "headShift"] as const) {
    for (const ax of ["left", "up", "forward"] as const) {
      f.push([(p) => p[key][ax], (p, v) => { p[key][ax] = v; }]);
    }
  }
  for (const side of ["left", "right"] as const) {
    for (const k of ["elevation", "plane", "elbowFlexion"] as const) {
      f.push([(p) => p.arms[side][k], (p, v) => { p.arms[side][k] = v; }]);
    }
    for (const k of ["hipFlexion", "hipAbduction", "kneeFlexion"] as const) {
      f.push([(p) => p.legs[side][k], (p, v) => { p.legs[side][k] = v; }]);
    }
  }
  return f;
})();

function clonePose(p: BodyPose): BodyPose {
  return {
    ...p,
    pelvisShift: { ...p.pelvisShift },
    headShift: { ...p.headShift },
    arms: { left: { ...p.arms.left }, right: { ...p.arms.right } },
    legs: { left: { ...p.legs.left }, right: { ...p.legs.right } },
  };
}

export interface Keyframe {
  t: number;
  pose: BodyPose;
  /** true = the body momentarily stops here (zero velocity); false = it passes through. */
  stop: boolean;
}

/**
 * Cubic Hermite interpolation through keyframes. Stop keys get zero velocity (address, top of
 * the backswing, finish); pass-through keys get a Catmull-Rom velocity so impact is not a pause.
 */
export function keyframePose(keys: Keyframe[], t: number): BodyPose {
  if (t <= keys[0].t) return clonePose(keys[0].pose);
  const last = keys[keys.length - 1];
  if (t >= last.t) return clonePose(last.pose);
  let i = 0;
  while (keys[i + 1].t < t) i++;
  const a = keys[i];
  const b = keys[i + 1];
  const h = b.t - a.t;
  const s = (t - a.t) / h;
  const h00 = 2 * s ** 3 - 3 * s ** 2 + 1;
  const h10 = s ** 3 - 2 * s ** 2 + s;
  const h01 = -2 * s ** 3 + 3 * s ** 2;
  const h11 = s ** 3 - s ** 2;
  const tangent = (k: number, get: NumericPath): number => {
    const key = keys[k];
    if (key.stop || k === 0 || k === keys.length - 1) return 0;
    return (get(keys[k + 1].pose) - get(keys[k - 1].pose)) / (keys[k + 1].t - keys[k - 1].t);
  };
  const out = clonePose(a.pose);
  for (const [get, set] of FIELDS) {
    const v = h00 * get(a.pose) + h10 * h * tangent(i, get) + h01 * get(b.pose) + h11 * h * tangent(i + 1, get);
    set(out, v);
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Synthetic golf swing

export interface SynthSwingOptions {
  view: "face-on" | "down-the-line";
  handedness: "right" | "left";
  fps: number;
  /** Seconds of stillness at address before the takeaway. */
  preS: number;
  backswingS: number;
  downswingS: number;
  /** Seconds from impact to the finish. */
  followS: number;
  /** Seconds of stillness held at the finish. */
  postS: number;
  /** Shoulder turn about the spine at the top (deg). */
  shoulderTurn: number;
  /** Pelvis turn at the top (deg). */
  hipTurn: number;
  /** Lead elbow flexion at the top (deg). */
  leadElbowTop: number;
  addressBend: number;
  impactBend: number;
  /** Pelvis shift toward the target (m) at the top and at impact. */
  hipSwayTop: number;
  hipSwayImpact: number;
  /** Total head shift toward the target (m, pelvis shift included) at the top and at impact. */
  headSwayTop: number;
  headSwayImpact: number;
  /** Head rise (m) at the top and at impact. */
  headLiftTop: number;
  headLiftImpact: number;
  kneeFlexAddress: number;
  /** Each leg's abduction at address (sets stance width). */
  stanceAbduction: number;
  camera?: Partial<SynthCamera>;
  noise?: Partial<NoiseOptions>;
  dropout?: number;
  seed?: number;
}

export const DEFAULT_SYNTH_SWING: SynthSwingOptions = {
  view: "face-on",
  handedness: "right",
  fps: 30,
  preS: 1.0,
  backswingS: 0.8,
  downswingS: 0.8 / 3,
  followS: 0.7,
  postS: 0.8,
  shoulderTurn: 85,
  hipTurn: 45,
  leadElbowTop: 10,
  addressBend: 40,
  impactBend: 36,
  hipSwayTop: -0.03,
  hipSwayImpact: 0.05,
  headSwayTop: -0.02,
  headSwayImpact: -0.03,
  headLiftTop: 0.01,
  headLiftImpact: 0.02,
  kneeFlexAddress: 20,
  stanceAbduction: 7,
};

export interface SynthSwing {
  track: PoseTrack;
  /** Ground-truth event frames. Toe-up and mid-follow-through are keyframe times (there is no club). */
  events: SwingEvents;
  options: SynthSwingOptions;
  /** The pose function, for tests that need noiseless positions at any time. */
  poseAt: (tS: number) => BodyPose;
}

/**
 * A full swing from address to a held finish. Poses are written for a right-handed golfer and
 * mirrored for a left-hander (turn signs flip and the lead arm becomes the right arm).
 */
export function synthSwing(options: Partial<SynthSwingOptions> = {}): SynthSwing {
  const o: SynthSwingOptions = { ...DEFAULT_SYNTH_SWING, ...options };
  const rh = o.handedness === "right";
  const dir = rh ? 1 : -1;
  // Right-hander face-on faces the camera; down-the-line the camera sits behind the hands, so a
  // right-hander faces image right and a left-hander image left.
  const facing = o.view === "face-on" ? 0 : 90 * dir;

  const base = (): BodyPose => {
    const p = neutralPose();
    p.facing = facing;
    p.trunkBend = o.addressBend;
    for (const side of ["left", "right"] as const) {
      p.legs[side] = { hipFlexion: 8, hipAbduction: o.stanceAbduction, kneeFlexion: o.kneeFlexAddress };
    }
    return p;
  };
  const lead = rh ? "left" : "right";
  const trail = rh ? "right" : "left";
  // Turning away from the target is negative for a right-hander (toward the golfer's right).
  const setTurn = (p: BodyPose, thorax: number, pelvis: number) => {
    p.thoraxTurn = -dir * thorax;
    p.pelvisTurn = -dir * pelvis;
  };
  // Shifts toward the target: the target is on the golfer's left for a right-hander.
  const towardTarget = (m: number) => dir * m;

  const address = base();
  address.arms[lead] = { elevation: 45, plane: 105, elbowFlexion: 5 };
  address.arms[trail] = { elevation: 45, plane: 105, elbowFlexion: 10 };

  const toeUp = base();
  setTurn(toeUp, 35, 15);
  toeUp.arms[lead] = { elevation: 60, plane: 125, elbowFlexion: 5 };
  toeUp.arms[trail] = { elevation: 55, plane: 85, elbowFlexion: 30 };
  toeUp.pelvisShift.left = towardTarget(o.hipSwayTop / 2);

  const top = base();
  setTurn(top, o.shoulderTurn, o.hipTurn);
  top.arms[lead] = { elevation: 125, plane: 150, elbowFlexion: o.leadElbowTop };
  top.arms[trail] = { elevation: 100, plane: 30, elbowFlexion: 95 };
  top.pelvisShift.left = towardTarget(o.hipSwayTop);
  top.headShift = { left: towardTarget(o.headSwayTop - o.hipSwayTop), up: o.headLiftTop, forward: 0 };
  top.legs[lead].kneeFlexion = o.kneeFlexAddress + 8;

  const impact = base();
  setTurn(impact, -10, -35);
  impact.trunkBend = o.impactBend;
  impact.arms[lead] = { elevation: 42, plane: 100, elbowFlexion: 0 };
  impact.arms[trail] = { elevation: 42, plane: 110, elbowFlexion: 15 };
  impact.pelvisShift.left = towardTarget(o.hipSwayImpact);
  impact.headShift = { left: towardTarget(o.headSwayImpact - o.hipSwayImpact), up: o.headLiftImpact, forward: 0 };

  const midFollow = base();
  setTurn(midFollow, -60, -55);
  midFollow.trunkBend = 30;
  midFollow.arms[lead] = { elevation: 75, plane: 45, elbowFlexion: 40 };
  midFollow.arms[trail] = { elevation: 80, plane: 120, elbowFlexion: 10 };
  midFollow.pelvisShift.left = towardTarget(o.hipSwayImpact * 1.2);

  const finish = base();
  setTurn(finish, -100, -80);
  finish.trunkBend = 10;
  finish.arms[lead] = { elevation: 130, plane: 60, elbowFlexion: 100 };
  finish.arms[trail] = { elevation: 130, plane: 130, elbowFlexion: 60 };
  finish.pelvisShift.left = towardTarget(o.hipSwayImpact * 1.4);
  finish.legs[trail].kneeFlexion = 35;

  const t0 = o.preS;
  const tTop = t0 + o.backswingS;
  const tImpact = tTop + o.downswingS;
  const tMidFollow = tImpact + o.followS * 0.2;
  const tFinish = tImpact + o.followS;
  const keys: Keyframe[] = [
    { t: t0, pose: address, stop: true },
    { t: t0 + o.backswingS * 0.35, pose: toeUp, stop: false },
    { t: tTop, pose: top, stop: true },
    { t: tImpact, pose: impact, stop: false },
    { t: tMidFollow, pose: midFollow, stop: false },
    { t: tFinish, pose: finish, stop: true },
  ];
  const poseAt = (tS: number) => keyframePose(keys, tS);
  const durationS = tFinish + o.postS;
  const track = synthTrack(poseAt, {
    fps: o.fps,
    durationS,
    camera: o.camera,
    noise: o.noise,
    dropout: o.dropout,
    seed: o.seed,
  });

  // Lead arm parallel to the ground: the noiseless lead wrist crosses the lead shoulder's height.
  const leadWrist = rh ? LM.LEFT_WRIST : LM.RIGHT_WRIST;
  const leadShoulder = rh ? LM.LEFT_SHOULDER : LM.RIGHT_SHOULDER;
  const armAbove = (tS: number) => {
    const s = scenePoints(poseAt(tS));
    return s[leadShoulder].y - s[leadWrist].y;
  };
  const crossing = (from: number, to: number): number => {
    const n = Math.round((to - from) * o.fps);
    let prev = armAbove(from);
    for (let k = 1; k <= n; k++) {
      const tS = from + k / o.fps;
      const cur = armAbove(tS);
      if (Math.sign(cur) !== Math.sign(prev)) {
        return Math.abs(cur) < Math.abs(prev) ? Math.round(tS * o.fps) : Math.round(tS * o.fps) - 1;
      }
      prev = cur;
    }
    return Math.round(((from + to) / 2) * o.fps);
  };
  const frame = (tS: number) => Math.round(tS * o.fps);
  const events: SwingEvents = {
    frames: [
      frame(t0),
      frame(t0 + o.backswingS * 0.35),
      crossing(t0, tTop),
      frame(tTop),
      crossing(tTop, tImpact),
      frame(tImpact),
      frame(tMidFollow),
      frame(tFinish),
    ],
    confidence: Array(8).fill(1),
  };
  return { track, events, options: o, poseAt };
}
