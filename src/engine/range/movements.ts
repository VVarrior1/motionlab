/**
 * Declarative definitions of the range-of-motion movements.
 *
 * Each movement names the joint angle to measure on each side and whether to measure it in the
 * image plane (2D) or from MediaPipe's 3D world landmarks. 2D is used when the movement happens in
 * a plane parallel to the camera sensor (the person stands front-on or side-on as instructed), where
 * it is the more accurate of the two; 3D is used when the limb moves toward the camera.
 *
 * Normative ranges: American Academy of Orthopaedic Surgeons, as tabulated in Greene & Heckman,
 * "The Clinical Measurement of Joint Motion" (AAOS, 1994). These are typical adult maxima, not
 * pass/fail limits.
 */
import { LM } from "../types";

export type Side = "left" | "right";
export const SIDES: readonly Side[] = ["left", "right"];

export type MovementId = "shoulder-abduction" | "shoulder-flexion" | "elbow-flexion" | "squat" | "hip-abduction";

export interface AngleSpec {
  space: "2d" | "3d";
  /** Landmark triple A-B-C per side; the angle is measured at B. */
  points: Record<Side, readonly [number, number, number]>;
  /**
   * Maps the angle at B to the clinical angle:
   * 'angle'     as measured (shoulder: trunk-to-arm angle)
   * '180-minus' flexion of a straight-at-rest joint (elbow, knee)
   * 'minus-90'  abduction from a perpendicular rest (thigh against the pelvis line)
   */
  transform: "angle" | "180-minus" | "minus-90";
}

export interface RepThresholds {
  /** A rep starts when the angle rises above this (deg)... */
  enter: number;
  /** ...and ends when it falls back below this (deg). enter - exit is the hysteresis. */
  exit: number;
  /** Peaks lower than this (deg) are not counted as reps. */
  minPeak: number;
  /** Reps shorter or longer than these (ms) are discarded as twitches or pauses. */
  minDurationMs: number;
  maxDurationMs: number;
  /** A rep only starts while the angle is rising faster than this (deg/s), so slow drift does not count. */
  minVelocity: number;
}

export interface NormativeRange {
  min: number;
  max: number;
  source: string;
}

/** Compensation check run at every rep. */
export interface TrunkLeanCheck {
  kind: "trunk-lean";
  /** Flag the rep when the trunk's image-plane lean changes by more than this (deg) from rep start to peak. */
  maxDeg: number;
  /** Shown with the flag. */
  explanation: string;
}

export interface Movement {
  id: MovementId;
  name: string;
  /** Where to stand relative to the camera, shown before the set. */
  setup: string;
  camera: "front" | "side";
  angle: AngleSpec;
  rep: RepThresholds;
  normal: NormativeRange;
  compensation: TrunkLeanCheck | null;
}

const AAOS = "AAOS (Greene & Heckman, The Clinical Measurement of Joint Motion, 1994)";

/**
 * 10° is a chosen threshold, not a clinical standard: it is well above the lean measured on a
 * still, upright stance with landmark noise, and a lean that size is plainly visible on video.
 */
const TRUNK_LEAN_DEG = 10;

export const MOVEMENTS: Record<MovementId, Movement> = {
  "shoulder-abduction": {
    id: "shoulder-abduction",
    name: "Shoulder abduction",
    setup: "Face the camera, whole upper body in view. Raise your arms out to the sides, thumbs up, as high as you can.",
    camera: "front",
    angle: {
      space: "2d",
      points: {
        left: [LM.LEFT_HIP, LM.LEFT_SHOULDER, LM.LEFT_ELBOW],
        right: [LM.RIGHT_HIP, LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW],
      },
      transform: "angle",
    },
    rep: { enter: 35, exit: 25, minPeak: 60, minDurationMs: 600, maxDurationMs: 15000, minVelocity: 15 },
    normal: { min: 0, max: 180, source: AAOS },
    compensation: {
      kind: "trunk-lean",
      maxDeg: TRUNK_LEAN_DEG,
      explanation: "Leaning sideways makes the arm look higher than the shoulder actually moved.",
    },
  },
  "shoulder-flexion": {
    id: "shoulder-flexion",
    name: "Shoulder flexion",
    setup: "Stand side-on, the arm you are testing nearest the camera. Raise it forward and up as high as you can.",
    camera: "side",
    angle: {
      space: "2d",
      points: {
        left: [LM.LEFT_HIP, LM.LEFT_SHOULDER, LM.LEFT_ELBOW],
        right: [LM.RIGHT_HIP, LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW],
      },
      transform: "angle",
    },
    rep: { enter: 35, exit: 25, minPeak: 60, minDurationMs: 600, maxDurationMs: 15000, minVelocity: 15 },
    normal: { min: 0, max: 180, source: AAOS },
    compensation: {
      kind: "trunk-lean",
      maxDeg: TRUNK_LEAN_DEG,
      explanation: "Leaning back makes the arm look higher than the shoulder actually moved.",
    },
  },
  "elbow-flexion": {
    id: "elbow-flexion",
    name: "Elbow flexion",
    setup: "Face the camera, arms by your sides, palms forward. Bend your elbows as far as you can, then straighten.",
    camera: "front",
    angle: {
      // The forearm swings toward the camera, so the image-plane angle would be foreshortened.
      space: "3d",
      points: {
        left: [LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST],
        right: [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, LM.RIGHT_WRIST],
      },
      transform: "180-minus",
    },
    rep: { enter: 40, exit: 30, minPeak: 70, minDurationMs: 500, maxDurationMs: 15000, minVelocity: 15 },
    normal: { min: 0, max: 150, source: AAOS },
    compensation: null,
  },
  squat: {
    id: "squat",
    name: "Squat (knee flexion)",
    setup: "Stand side-on, feet hip-width apart, whole body in view. Squat as deep as is comfortable, then stand up.",
    camera: "side",
    angle: {
      space: "2d",
      points: {
        left: [LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE],
        right: [LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE],
      },
      transform: "180-minus",
    },
    rep: { enter: 30, exit: 20, minPeak: 45, minDurationMs: 700, maxDurationMs: 15000, minVelocity: 15 },
    normal: { min: 0, max: 135, source: AAOS },
    compensation: null,
  },
  "hip-abduction": {
    id: "hip-abduction",
    name: "Standing hip abduction",
    setup: "Face the camera, whole body in view, hold a chair for balance. Lift one leg out to the side, knee straight.",
    camera: "front",
    angle: {
      space: "2d",
      points: {
        left: [LM.RIGHT_HIP, LM.LEFT_HIP, LM.LEFT_KNEE],
        right: [LM.LEFT_HIP, LM.RIGHT_HIP, LM.RIGHT_KNEE],
      },
      transform: "minus-90",
    },
    rep: { enter: 12, exit: 7, minPeak: 18, minDurationMs: 500, maxDurationMs: 15000, minVelocity: 10 },
    normal: { min: 0, max: 45, source: AAOS },
    compensation: {
      kind: "trunk-lean",
      maxDeg: TRUNK_LEAN_DEG,
      explanation: "Leaning the trunk over the standing leg lifts the moving leg without the hip doing the work.",
    },
  },
};

export const MOVEMENT_LIST: readonly Movement[] = Object.values(MOVEMENTS);
