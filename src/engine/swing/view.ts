/**
 * Which way is the camera looking at the golfer, and which hand is the lead?
 *
 * View: face-on, the camera sees both shoulders and both hips side by side; down-the-line, it
 * looks along the target line and the shoulders overlap. The ratio of apparent shoulder and hip
 * width to torso length at address separates the two.
 *
 * Handedness: face-on, a right-hander's hands travel to image LEFT from address to the top.
 * Down-the-line, the camera sits behind the hands, so a right-hander faces image RIGHT (toes and
 * nose point right of heels and ears).
 */
import { LM, type PoseFrame, type PoseTrack } from "../types";
import { dist2, midPixels, toPixels, torsoLengthPixels } from "../geometry";

export type CameraView = "face-on" | "down-the-line" | "unknown";
export type Handedness = "right" | "left" | "unknown";

export interface ViewThresholds {
  /** Width ratio at or above which the view is face-on. */
  faceOnMin: number;
  /** Width ratio at or below which the view is down-the-line. */
  downTheLineMax: number;
  /** Minimum normalised evidence (torso lengths) for a handedness call. */
  handednessMin: number;
}

/**
 * Thresholds on the address width ratio. On GolfDB splits 2-4 the ratio's 5th-95th percentile
 * range is 0.50-0.70 for face-on clips (n = 347) and 0.04-0.17 for down-the-line (n = 436), so
 * the thresholds sit in the gap; ratios between them are reported as 'unknown' (GolfDB's
 * 'other' camera angles mostly land there or in the down-the-line range).
 */
export const DEFAULT_VIEW_THRESHOLDS: ViewThresholds = {
  faceOnMin: 0.4,
  downTheLineMax: 0.25,
  handednessMin: 0.05,
};

export interface ViewEstimate {
  view: CameraView;
  handedness: Handedness;
  /** (apparent shoulder width + hip width) / (2 · torso length) at address. ~1 face-on, ~0.2 down-the-line. */
  widthRatio: number;
  /** Signed handedness evidence in torso lengths: positive = right-handed. */
  handednessEvidence: number;
}

function median(values: number[]): number {
  const s = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (s.length === 0) return Number.NaN;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Detected frames within `radius` of `center`, so a single bad frame does not decide the view. */
function framesAround(track: PoseTrack, center: number, radius: number): PoseFrame[] {
  const out: PoseFrame[] = [];
  for (let i = Math.max(0, center - radius); i <= Math.min(track.frames.length - 1, center + radius); i++) {
    if (track.frames[i].ok) out.push(track.frames[i]);
  }
  return out;
}

function widthRatio(f: PoseFrame, W: number, H: number): number {
  const sh = dist2(toPixels(f.img[LM.LEFT_SHOULDER], W, H), toPixels(f.img[LM.RIGHT_SHOULDER], W, H));
  const hp = dist2(toPixels(f.img[LM.LEFT_HIP], W, H), toPixels(f.img[LM.RIGHT_HIP], W, H));
  return (sh + hp) / (2 * torsoLengthPixels(f, W, H));
}

/** Image-x direction the golfer faces, in torso lengths: positive = facing image right. */
function facingEvidence(f: PoseFrame, W: number, H: number): number {
  const torso = torsoLengthPixels(f, W, H);
  const toe = midPixels(f.img[LM.LEFT_FOOT_INDEX], f.img[LM.RIGHT_FOOT_INDEX], W, H);
  const heel = midPixels(f.img[LM.LEFT_HEEL], f.img[LM.RIGHT_HEEL], W, H);
  const ears = midPixels(f.img[LM.LEFT_EAR], f.img[LM.RIGHT_EAR], W, H);
  const nose = toPixels(f.img[LM.NOSE], W, H);
  return ((toe.x - heel.x) + (nose.x - ears.x)) / torso;
}

function handsX(f: PoseFrame, W: number, H: number): number {
  return midPixels(f.img[LM.LEFT_WRIST], f.img[LM.RIGHT_WRIST], W, H).x;
}

/**
 * Classify the camera view and handedness of one swing.
 * @param addressFrame frame index of address
 * @param topFrame     frame index of the top of the backswing
 */
export function classifyView(
  track: PoseTrack,
  addressFrame: number,
  topFrame: number,
  thresholds: ViewThresholds = DEFAULT_VIEW_THRESHOLDS,
): ViewEstimate {
  const { width: W, height: H } = track;
  const around = framesAround(track, addressFrame, 2);
  const ratio = median(around.map((f) => widthRatio(f, W, H)));
  let view: CameraView = "unknown";
  if (ratio >= thresholds.faceOnMin) view = "face-on";
  else if (ratio <= thresholds.downTheLineMax) view = "down-the-line";

  let evidence = Number.NaN;
  if (view === "down-the-line") {
    evidence = median(around.map((f) => facingEvidence(f, W, H)));
  } else {
    // At the top the shoulders have turned side-on and the hands are back near the body's
    // centre line, so use the largest sideways excursion during the backswing instead.
    const torso = median(around.map((f) => torsoLengthPixels(f, W, H)));
    const x0 = median(around.map((f) => handsX(f, W, H)));
    let dx = 0;
    for (let i = addressFrame; i <= topFrame; i++) {
      const f = track.frames[i];
      if (!f.ok) continue;
      const d = handsX(f, W, H) - x0;
      if (Math.abs(d) > Math.abs(dx)) dx = d;
    }
    // Hands move to image left (negative dx) for a right-hander.
    evidence = -dx / torso;
  }
  let handedness: Handedness = "unknown";
  if (Number.isFinite(evidence) && Math.abs(evidence) >= thresholds.handednessMin) {
    handedness = evidence > 0 ? "right" : "left";
  }
  return { view, handedness, widthRatio: ratio, handednessEvidence: evidence };
}
