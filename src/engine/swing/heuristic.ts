/**
 * Rule-based detector of the eight GolfDB swing events from body kinematics only.
 *
 * It is the fallback when the learned model is unavailable and the baseline published next to it.
 * Every rule reads one signal from signals.ts:
 *
 *   top           highest hand position before the fastest hand movement (the downswing)
 *   address       hand-motion onset (last frame slower than a fraction of the peak speed before
 *                 the backswing), moved earlier by a calibrated lead: GolfDB marks address when
 *                 the club head starts moving, and the hands follow later
 *   impact        lowest hand position between the top and the follow-through
 *   mid-backswing hands cross lead-shoulder height on the way up (lead arm parallel to the ground)
 *   mid-downswing hands cross lead-shoulder height on the way down
 *   finish        the hands' follow-through high point plus a calibrated lag
 *   toe-up, mid-follow-through
 *                 defined by the CLUB shaft being parallel to the ground, which pose landmarks do
 *                 not see; placed at a fixed fraction of a measured interval (constants below).
 *
 * Calibrated constants are medians over GolfDB splits 2-4 only, so split 1 stays a held-out test.
 * Measured on split 1 (350 clips): PCE 55.4% on raw tracks via
 * `npx tsx scripts/eval-golfdb.ts --split 1 --predictor heuristic`, 57.2% on tracks smoothed
 * the way analyzeSwing smooths them.
 */
import { LM, type PoseTrack, type SwingEvents } from "../types";
import { meanVisibility } from "../geometry";
import { argMax, argMin, computeSwingSignals, findCrossing, movingAverage, type SwingSignals } from "./signals";
import { classifyView, type Handedness } from "./view";

export interface HeuristicOptions {
  /** Hand speed below this fraction of the swing's peak hand speed counts as still (address). */
  stillFraction: number;
  /**
   * Address = hand-motion onset - addressLead × (onset -> top interval). 0.62 is the median of
   * (onset - labelled address) / (top - onset) on GolfDB splits 2-4 (n = 695 clips whose top was
   * found within 3 frames). Scaling by the backswing keeps it right for slow-motion clips.
   */
  addressLead: number;
  /**
   * Finish = hands' follow-through high point + finishLag × (impact -> high point interval).
   * 1.0 is the median of that ratio on GolfDB splits 2-4 (n = 795).
   */
  finishLag: number;
  /** The hands have settled (end of a captured swing window) below this fraction of the peak speed. */
  settleFraction: number;
  /**
   * Toe-up sits at this fraction of the address -> mid-backswing interval: 0.74 is the median of
   * that fraction in GolfDB's hand labels on splits 2-4 (n = 1050), so split 1 stays unseen.
   */
  toeUpFraction: number;
  /** Mid-follow-through sits at this fraction of the impact -> hands-back-at-shoulder-height interval. */
  midFollowFraction: number;
}

export const DEFAULT_HEURISTIC_OPTIONS: HeuristicOptions = {
  stillFraction: 0.1,
  addressLead: 0.62,
  finishLag: 1.0,
  settleFraction: 0.05,
  toeUpFraction: 0.74,
  midFollowFraction: 0.5,
};

const MIN_DETECTED_FRAMES = 10;
/** Hands rise more than this (torso lengths) from address to the top in any full swing. */
const MIN_BACKSWING_RISE = 0.5;
/**
 * Fallbacks when the hands never cross shoulder height (a short swing): the medians of GolfDB's
 * real-time labels put mid-backswing at 0.70 of address -> top and mid-downswing at 0.53 of top -> impact.
 */
const MID_BACKSWING_FALLBACK = 0.7;
const MID_DOWNSWING_FALLBACK = 0.53;
const CONFIDENCE_LANDMARKS = [LM.LEFT_WRIST, LM.RIGHT_WRIST, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER];

/** Hand speed used by every rule: the raw central difference averaged over 3 frames. */
export function swingSpeed(s: SwingSignals): number[] {
  return movingAverage(s.handSpeed, 1);
}

/** True if the hands were above the shoulders at some frame in [from, to]. */
export function handsWentOverhead(s: SwingSignals, from: number, to: number): boolean {
  for (let k = Math.max(0, from); k <= to; k++) if (s.handAboveShoulders[k] > 0) return true;
  return false;
}

/** The fastest hand-speed frame that comes after the hands have been above the shoulders. */
function downswingPeak(s: SwingSignals, speed: number[]): number {
  const order = speed.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0]);
  for (const [, i] of order) if (handsWentOverhead(s, 0, i - 1)) return i;
  return order[0][1];
}

/**
 * Walk back from the top: past the pause at the top (slow), through the backswing (fast, and the
 * hands must have dropped at least MIN_BACKSWING_RISE below the top), to the first still frame.
 */
function findTakeawayOnset(s: SwingSignals, speed: number[], top: number, still: number, earliest: number): number {
  const topHeight = s.handHeight[top];
  let i = top;
  while (i > earliest && speed[i] < still) i--;
  while (i > earliest && (speed[i] >= still || topHeight - s.handHeight[i] < MIN_BACKSWING_RISE)) i--;
  return i;
}

/** The frames of a swing as the hands show it; every event rule hangs off these. */
export interface SwingSpan {
  /** Last still frame of the hands before the backswing. */
  onset: number;
  top: number;
  impact: number;
  /** Highest hand position after impact. */
  followPeak: number;
  /** First frame after the follow-through high point where the hands have settled. */
  settle: number;
  /** Peak smoothed hand speed (torso lengths per second). */
  peakSpeed: number;
}

/**
 * Locate address, top, impact and finish around a downswing hand-speed peak, searching only
 * within [from, to] so a long track with several swings can be handled one swing at a time.
 */
export function locateSwing(
  s: SwingSignals,
  speed: number[],
  peak: number,
  options: Pick<HeuristicOptions, "stillFraction" | "settleFraction"> = DEFAULT_HEURISTIC_OPTIONS,
  from = 0,
  to = speed.length - 1,
): SwingSpan {
  const peakSpeed = speed[peak];
  const top = argMax(s.handHeight, from, peak);
  const onset = findTakeawayOnset(s, speed, top, options.stillFraction * peakSpeed, from);

  // The follow-through starts once the hands are below the midpoint between top and address
  // heights; the highest point after that is where the hands finish.
  const midLevel = (s.handHeight[top] + s.handHeight[onset]) / 2;
  let pastMid = findCrossing(s.handHeight, midLevel, top, to);
  if (pastMid < 0) pastMid = Math.min(to, peak);
  // Look for the follow-through high point within ~2 s of the downswing, not at a later swing.
  const followPeak = argMax(s.handHeight, pastMid, Math.min(to, pastMid + Math.round(framesPerSecond(s) * 2)));
  const impact = argMin(s.handHeight, top, Math.max(top, followPeak));

  let settle = -1;
  const settled = options.settleFraction * peakSpeed;
  for (let i = Math.max(impact, followPeak); i <= to; i++) {
    if (speed[i] < settled) { settle = i; break; }
  }
  if (settle < 0) settle = followPeak > impact ? followPeak : to;
  return { onset, top, impact, followPeak, settle, peakSpeed };
}

function framesPerSecond(s: SwingSignals): number {
  const n = s.t.length;
  if (n < 2) return 30;
  return ((n - 1) * 1000) / (s.t[n - 1] - s.t[0]);
}

export interface HeuristicDetail {
  events: SwingEvents;
  handedness: Handedness;
  /** Peak smoothed hand speed of the swing, torso lengths per second. */
  peakHandSpeed: number;
  /** The hand-motion frames the events were derived from. */
  span: SwingSpan;
}

/** As heuristicEvents, plus the handedness and peak hand speed it found on the way. */
export function heuristicDetail(track: PoseTrack, options: Partial<HeuristicOptions> = {}): HeuristicDetail {
  const o = { ...DEFAULT_HEURISTIC_OPTIONS, ...options };
  const s = computeSwingSignals(track);
  const detected = s.detected.filter(Boolean).length;
  if (detected < MIN_DETECTED_FRAMES) {
    throw new Error(`heuristicEvents: only ${detected} frames with a pose`);
  }
  const speed = swingSpeed(s);
  const span = locateSwing(s, speed, downswingPeak(s, speed), o);
  const { onset, top, impact, followPeak, peakSpeed } = span;
  const n = track.frames.length;
  const address = Math.max(0, Math.round(onset - o.addressLead * (top - onset)));
  const finish = Math.min(n - 1, Math.max(followPeak, Math.round(followPeak + o.finishLag * (followPeak - impact))));

  const { handedness } = classifyView(track, onset, top);
  // The lead shoulder is the left one for a right-hander; when unknown, use the shoulder midpoint.
  const lead = handedness === "right" ? s.handAboveLeftShoulder
    : handedness === "left" ? s.handAboveRightShoulder
      : s.handAboveShoulders;

  let midBack = findCrossing(lead, 0, address, top);
  if (midBack < 0) midBack = Math.round(address + MID_BACKSWING_FALLBACK * (top - address));
  let midDown = findCrossing(lead, 0, top, impact);
  if (midDown < 0) midDown = Math.round(top + MID_DOWNSWING_FALLBACK * (impact - top));
  let handsUp = findCrossing(lead, 0, impact, finish);
  if (handsUp < 0) handsUp = finish;
  const toeUp = Math.round(address + o.toeUpFraction * (midBack - address));
  const midFollow = Math.round(impact + o.midFollowFraction * (handsUp - impact));

  const frames = [address, toeUp, midBack, top, midDown, impact, midFollow, finish];
  // Enforce the contract's non-decreasing order in case a rule misfires on a strange clip.
  for (let i = 1; i < frames.length; i++) frames[i] = Math.max(frames[i], frames[i - 1]);
  const confidence = frames.map((f) => meanVisibility(track.frames[f], CONFIDENCE_LANDMARKS));
  return { events: { frames, confidence }, handedness, peakHandSpeed: peakSpeed, span };
}

/**
 * Locate the eight swing events (SWING_EVENTS order) in a track holding one swing.
 * Confidence is the mean visibility of the wrists and shoulders at each chosen frame; it says
 * how well the body was seen, not how sure the rule is. Throws when fewer than 10 frames have a pose.
 */
export function heuristicEvents(track: PoseTrack, options: Partial<HeuristicOptions> = {}): SwingEvents {
  return heuristicDetail(track, options).events;
}
