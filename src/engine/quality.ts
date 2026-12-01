/**
 * Per-frame tracking quality: are the landmarks a measurement needs visible and inside the frame?
 * The hint is written for the person in front of the camera, so it names a body part and an action.
 */
import { LM, type PoseFrame, type PoseTrack } from "./types";

export type BodyRegion = "head" | "shoulders" | "arms" | "hands" | "hips" | "knees" | "feet";

const REGION_OF: Record<number, BodyRegion> = {};
const REGIONS: [BodyRegion, number[]][] = [
  ["head", [LM.NOSE, LM.LEFT_EYE_INNER, LM.LEFT_EYE, LM.LEFT_EYE_OUTER, LM.RIGHT_EYE_INNER, LM.RIGHT_EYE,
    LM.RIGHT_EYE_OUTER, LM.LEFT_EAR, LM.RIGHT_EAR, LM.MOUTH_LEFT, LM.MOUTH_RIGHT]],
  ["shoulders", [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER]],
  ["arms", [LM.LEFT_ELBOW, LM.RIGHT_ELBOW]],
  ["hands", [LM.LEFT_WRIST, LM.RIGHT_WRIST, LM.LEFT_PINKY, LM.RIGHT_PINKY, LM.LEFT_INDEX, LM.RIGHT_INDEX,
    LM.LEFT_THUMB, LM.RIGHT_THUMB]],
  ["hips", [LM.LEFT_HIP, LM.RIGHT_HIP]],
  ["knees", [LM.LEFT_KNEE, LM.RIGHT_KNEE]],
  ["feet", [LM.LEFT_ANKLE, LM.RIGHT_ANKLE, LM.LEFT_HEEL, LM.RIGHT_HEEL, LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX]],
];
for (const [region, idx] of REGIONS) for (const i of idx) REGION_OF[i] = region;

/** Landmarks needed to see the whole body (golf, squats). */
export const FULL_BODY: readonly number[] = [
  LM.NOSE, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_WRIST,
  LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
];

export interface QualityOptions {
  /** Landmarks with visibility below this count as not seen. MediaPipe's own drawing default is 0.5. */
  minVisibility: number;
  /** A landmark closer than this to an edge (fraction of the frame) counts as leaving the frame. */
  edgeMargin: number;
}

export const DEFAULT_QUALITY_OPTIONS: QualityOptions = { minVisibility: 0.5, edgeMargin: 0.01 };

export interface FrameQuality {
  /** Fraction (0..1) of the required landmarks that are visible and inside the frame. */
  score: number;
  /** True when every required landmark is usable. */
  ok: boolean;
  /** Required landmarks with visibility below the threshold. */
  lowVisibility: number[];
  /** Required landmarks outside (or at the edge of) the frame. */
  outOfFrame: number[];
  /** Which side(s) of the frame the out-of-frame landmarks leave by. */
  edges: ("left" | "right" | "top" | "bottom")[];
  /** One plain sentence for the person being filmed, or null when tracking is fine. */
  hint: string | null;
}

function regionList(indices: number[]): BodyRegion[] {
  const seen = new Set<BodyRegion>();
  for (const i of indices) seen.add(REGION_OF[i]);
  // Report in head-to-toe order so the hint reads naturally.
  return REGIONS.map(([r]) => r).filter((r) => seen.has(r));
}

function joinRegions(regions: BodyRegion[]): string {
  if (regions.length <= 1) return regions.join("");
  return `${regions.slice(0, -1).join(", ")} and ${regions[regions.length - 1]}`;
}

/** "head is" but "feet are", "head and hands are". */
function verbFor(regions: BodyRegion[]): string {
  return regions.length === 1 && regions[0] === "head" ? "is" : "are";
}

function hintFor(outRegions: BodyRegion[], edges: FrameQuality["edges"], hiddenRegions: BodyRegion[]): string | null {
  if (outRegions.length > 0) {
    const what = `your ${joinRegions(outRegions)} ${verbFor(outRegions)} out of frame.`;
    // Only one side edge crossed: the person is off-centre, not too close.
    if (edges.length === 1 && (edges[0] === "left" || edges[0] === "right")) {
      return `Move toward the middle of the frame: ${what}`;
    }
    return `Step back: ${what}`;
  }
  if (hiddenRegions.length > 0) {
    return `Your ${joinRegions(hiddenRegions)} ${verbFor(hiddenRegions)} hard to see: add light or turn so the camera can see them.`;
  }
  return null;
}

/** Assess one frame for the given required landmarks. */
export function assessFrame(
  frame: PoseFrame,
  required: readonly number[] = FULL_BODY,
  options: Partial<QualityOptions> = {},
): FrameQuality {
  const o = { ...DEFAULT_QUALITY_OPTIONS, ...options };
  if (!frame.ok) {
    return {
      score: 0,
      ok: false,
      lowVisibility: [...required],
      outOfFrame: [],
      edges: [],
      hint: "No one detected: step into view of the camera.",
    };
  }
  const lowVisibility: number[] = [];
  const outOfFrame: number[] = [];
  const edges = new Set<FrameQuality["edges"][number]>();
  for (const i of required) {
    const lm = frame.img[i];
    const lo = o.edgeMargin;
    const hi = 1 - o.edgeMargin;
    let out = false;
    if (lm.x < lo) { edges.add("left"); out = true; }
    if (lm.x > hi) { edges.add("right"); out = true; }
    if (lm.y < lo) { edges.add("top"); out = true; }
    if (lm.y > hi) { edges.add("bottom"); out = true; }
    if (out) outOfFrame.push(i);
    else if (lm.v < o.minVisibility) lowVisibility.push(i);
  }
  const bad = lowVisibility.length + outOfFrame.length;
  const edgeList = [...edges];
  return {
    score: required.length === 0 ? 1 : 1 - bad / required.length,
    ok: bad === 0,
    lowVisibility,
    outOfFrame,
    edges: edgeList,
    hint: hintFor(regionList(outOfFrame), edgeList, regionList(lowVisibility)),
  };
}

export interface TrackQuality {
  /** Fraction of frames with a detected person. */
  detectedFraction: number;
  /** Fraction of frames where every required landmark is usable. */
  goodFraction: number;
  /** Mean per-frame score over all frames (0 for frames with no detection). */
  meanScore: number;
  /** The most frequent hint among the bad frames, or null when every frame is fine. */
  commonHint: string | null;
}

/** Summarise tracking quality over a whole track. */
export function assessTrack(
  track: PoseTrack,
  required: readonly number[] = FULL_BODY,
  options: Partial<QualityOptions> = {},
): TrackQuality {
  const n = track.frames.length;
  if (n === 0) return { detectedFraction: 0, goodFraction: 0, meanScore: 0, commonHint: null };
  let detected = 0, good = 0, score = 0;
  const hints = new Map<string, number>();
  for (const f of track.frames) {
    const q = assessFrame(f, required, options);
    if (f.ok) detected++;
    if (q.ok) good++;
    score += q.score;
    if (q.hint) hints.set(q.hint, (hints.get(q.hint) ?? 0) + 1);
  }
  let commonHint: string | null = null;
  let best = 0;
  for (const [h, c] of hints) if (c > best) { best = c; commonHint = h; }
  return { detectedFraction: detected / n, goodFraction: good / n, meanScore: score / n, commonHint };
}
