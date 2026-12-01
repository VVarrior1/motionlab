/**
 * Shared contract for the motion engine. Everything in src/engine is pure TypeScript:
 * no DOM, no React, no network. It runs the same in the browser, a worker, and Node tests.
 */

/** One pose landmark. `v` is the model's visibility score, 0..1. */
export interface Landmark {
  x: number;
  y: number;
  z: number;
  v: number;
}

/**
 * Pose output for one video frame (MediaPipe Pose Landmarker, 33 landmarks, BlazePose order).
 *
 * `img`:   normalised image coordinates. x right, y down, both 0..1 of the frame
 *          (so x and y are NOT in the same unit unless the frame is square: multiply by
 *          the track's width and height first). z is relative depth, same scale as x.
 * `world`: metres, origin at the hip midpoint. x right, y down, z away from the camera
 *          is positive. `v` copies the image-landmark visibility.
 * `ok`:    false when no person was detected; `img` and `world` are then all zeros.
 */
export interface PoseFrame {
  /** Milliseconds from the start of the clip or session. */
  t: number;
  img: Landmark[];
  world: Landmark[];
  ok: boolean;
}

/** A sequence of pose frames sampled at a (roughly) constant rate. */
export interface PoseTrack {
  /** Sampling rate of `frames` in frames per second of the SOURCE VIDEO timeline. */
  fps: number;
  /** Source frame size in pixels. Needed to make image coordinates aspect-correct. */
  width: number;
  height: number;
  frames: PoseFrame[];
}

/** BlazePose landmark indices. */
export const LM = {
  NOSE: 0,
  LEFT_EYE_INNER: 1,
  LEFT_EYE: 2,
  LEFT_EYE_OUTER: 3,
  RIGHT_EYE_INNER: 4,
  RIGHT_EYE: 5,
  RIGHT_EYE_OUTER: 6,
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  MOUTH_LEFT: 9,
  MOUTH_RIGHT: 10,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_PINKY: 17,
  RIGHT_PINKY: 18,
  LEFT_INDEX: 19,
  RIGHT_INDEX: 20,
  LEFT_THUMB: 21,
  RIGHT_THUMB: 22,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
  LEFT_HEEL: 29,
  RIGHT_HEEL: 30,
  LEFT_FOOT_INDEX: 31,
  RIGHT_FOOT_INDEX: 32,
} as const;

/** The eight golf swing events, in the order GolfDB (McNally et al., CVPRW 2019) defines them. */
export const SWING_EVENTS = [
  "address",
  "toe-up",
  "mid-backswing",
  "top",
  "mid-downswing",
  "impact",
  "mid-follow-through",
  "finish",
] as const;

export type SwingEventName = (typeof SWING_EVENTS)[number];

/** Where each of the eight events falls in a PoseTrack. */
export interface SwingEvents {
  /** Eight frame indices into `track.frames`, in SWING_EVENTS order, non-decreasing. */
  frames: number[];
  /** Eight scores, 0..1: the model's probability at the chosen frame. */
  confidence: number[];
}
