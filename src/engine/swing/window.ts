/**
 * Find swings inside a long recording, and capture them one by one from a live camera.
 *
 * A swing shows up as a hand-speed peak (in torso lengths per second, so it does not depend on
 * how far the camera is) that comes after the hands were above the shoulders: that rules out
 * walking, waving and practice waggles. Each window is framed like a GolfDB clip: some stillness
 * before the takeaway and the whole follow-through to the finish.
 */
import type { PoseFrame, PoseTrack } from "../types";
import { computeSwingSignals } from "./signals";
import { DEFAULT_HEURISTIC_OPTIONS, handsWentOverhead, locateSwing, swingSpeed } from "./heuristic";

export interface SwingWindowOptions {
  /**
   * Smallest downswing hand speed that counts as a swing (torso lengths per second). On GolfDB's
   * real-time clips (splits 2-4, smoothed, n = 567) the peak between top and mid-follow-through
   * has a median of 9.9 and a 5th percentile of 6.3. Slow-motion video falls below it by design.
   */
  minPeakSpeed: number;
  /** The top must be at most this long before the speed peak (s). */
  maxDownswingS: number;
  /** Address must be at most this long before the top (s). */
  maxBackswingS: number;
  /** Seconds kept before address. */
  preRollS: number;
  /** Seconds kept after the finish. */
  postRollS: number;
}

export const DEFAULT_WINDOW_OPTIONS: SwingWindowOptions = {
  minPeakSpeed: 5,
  maxDownswingS: 1.0,
  maxBackswingS: 3.0,
  preRollS: 1.0,
  postRollS: 0.5,
};

export interface SwingWindow {
  /** First frame of the window (inclusive). */
  start: number;
  /** Last frame of the window (inclusive). */
  end: number;
  /**
   * Hand-motion landmarks as the swing finder saw them (absolute frame indices): `address` is the
   * last still frame of the hands and `finish` the frame they settle. For the eight GolfDB events,
   * run analyzeSwing on the window.
   */
  address: number;
  top: number;
  impact: number;
  finish: number;
  /** Peak hand speed, torso lengths per second of the source timeline. */
  peakSpeed: number;
}

function localMaxima(values: number[], min: number): number[] {
  const out: number[] = [];
  for (let i = 1; i < values.length - 1; i++) {
    if (values[i] >= min && values[i] >= values[i - 1] && values[i] > values[i + 1]) out.push(i);
  }
  return out;
}

/** Locate every complete swing in a track, in time order. Windows never overlap. */
export function findSwingWindows(track: PoseTrack, options: Partial<SwingWindowOptions> = {}): SwingWindow[] {
  const o = { ...DEFAULT_WINDOW_OPTIONS, ...options };
  const n = track.frames.length;
  if (n < 3) return [];
  const s = computeSwingSignals(track);
  if (!Number.isFinite(s.torsoPx)) return [];
  const speed = swingSpeed(s);
  const dtMs = (track.frames[n - 1].t - track.frames[0].t) / (n - 1);
  const framesFor = (sec: number) => Math.round((sec * 1000) / dtMs);

  const windows: SwingWindow[] = [];
  // Strongest peaks first: the downswing outranks the follow-through peaks of the same swing,
  // which then fall inside its window and are skipped.
  const peaks = localMaxima(speed, o.minPeakSpeed).sort((a, b) => speed[b] - speed[a]);
  for (const peak of peaks) {
    if (windows.some((w) => peak >= w.start && peak <= w.end)) continue;
    const searchFrom = Math.max(0, peak - framesFor(o.maxDownswingS));
    if (!handsWentOverhead(s, searchFrom, peak)) continue;
    // Search for address no earlier than the end of the previous swing.
    const prevEnd = Math.max(0, ...windows.filter((w) => w.end < peak).map((w) => w.end + 1));
    const nextStart = Math.min(n - 1, ...windows.filter((w) => w.start > peak).map((w) => w.start - 1));
    // Bound the search so an arm raised overhead long before cannot pose as this swing's top.
    const from = Math.max(prevEnd, peak - framesFor(o.maxDownswingS + o.maxBackswingS));
    const span = locateSwing(s, speed, peak, DEFAULT_HEURISTIC_OPTIONS, from, nextStart);
    if (peak - span.top > framesFor(o.maxDownswingS)) continue;
    windows.push({
      start: Math.max(prevEnd, span.onset - framesFor(o.preRollS)),
      end: Math.min(nextStart, span.settle + framesFor(o.postRollS)),
      address: span.onset,
      top: span.top,
      impact: span.impact,
      finish: span.settle,
      peakSpeed: span.peakSpeed,
    });
  }
  return windows.sort((a, b) => a.start - b.start);
}

/** A track cut to one window. Timestamps keep the source timeline. */
export function sliceTrack(track: PoseTrack, start: number, end: number): PoseTrack {
  return { ...track, frames: track.frames.slice(start, end + 1) };
}

/** Shift a window's frame indices so they index into sliceTrack(track, window.start, window.end). */
export function relativeWindow(w: SwingWindow): SwingWindow {
  return {
    ...w,
    start: 0,
    end: w.end - w.start,
    address: w.address - w.start,
    top: w.top - w.start,
    impact: w.impact - w.start,
    finish: w.finish - w.start,
  };
}

export interface AutoCaptureOptions extends SwingWindowOptions {
  /** Frames older than this are dropped from the buffer (s). */
  bufferS: number;
  /** After the last fast hand movement, wait this long for the finish before cutting the swing (s). */
  waitAfterSwingS: number;
}

export const DEFAULT_AUTO_CAPTURE_OPTIONS: AutoCaptureOptions = {
  ...DEFAULT_WINDOW_OPTIONS,
  bufferS: 10,
  waitAfterSwingS: 1.5,
};

export interface CapturedSwing {
  /** The swing's frames, ready for analyzeSwing. */
  track: PoseTrack;
  /** Window in the captured track's own frame indices (start = 0). */
  window: SwingWindow;
}

/**
 * Streaming swing capture for a live camera: push every frame; when a swing has finished,
 * push returns it once.
 *
 * It keeps a rolling buffer, arms when hand speed passes the swing threshold, and once the hands
 * have been slow for `waitAfterSwingS` runs findSwingWindows on the buffer. Swings that end
 * before the last emitted one are never emitted twice.
 */
export class SwingAutoCapture {
  private readonly o: AutoCaptureOptions;
  private buffer: PoseFrame[] = [];
  private lastFastT = -Infinity;
  private armed = false;
  private emittedUntilT = -Infinity;

  constructor(
    private readonly width: number,
    private readonly height: number,
    options: Partial<AutoCaptureOptions> = {},
  ) {
    this.o = { ...DEFAULT_AUTO_CAPTURE_OPTIONS, ...options };
  }

  reset(): void {
    this.buffer = [];
    this.lastFastT = -Infinity;
    this.armed = false;
    this.emittedUntilT = -Infinity;
  }

  /** True while a fast movement has been seen and the capture is waiting for the finish. */
  get isArmed(): boolean {
    return this.armed;
  }

  push(frame: PoseFrame): CapturedSwing | null {
    this.buffer.push(frame);
    const oldest = frame.t - this.o.bufferS * 1000;
    while (this.buffer.length && this.buffer[0].t < oldest) this.buffer.shift();

    if (this.latestSpeed() >= this.o.minPeakSpeed) {
      this.armed = true;
      this.lastFastT = frame.t;
    }
    if (!this.armed || frame.t - this.lastFastT < this.o.waitAfterSwingS * 1000) return null;
    this.armed = false;

    const track = this.bufferTrack();
    const windows = findSwingWindows(track, this.o).filter((w) => track.frames[w.end].t > this.emittedUntilT);
    const w = windows[windows.length - 1];
    if (!w) return null;
    this.emittedUntilT = track.frames[w.end].t;
    return { track: sliceTrack(track, w.start, w.end), window: relativeWindow(w) };
  }

  /** Hand speed over the last few frames of the buffer, in torso lengths per second. */
  private latestSpeed(): number {
    const tail = this.buffer.slice(-4);
    if (tail.length < 3) return 0;
    const s = computeSwingSignals(this.bufferTrack(tail));
    if (!s.detected[tail.length - 1]) return 0;
    return s.handSpeed[tail.length - 2];
  }

  private bufferTrack(frames: PoseFrame[] = this.buffer): PoseTrack {
    const n = frames.length;
    const fps = n > 1 ? ((n - 1) * 1000) / (frames[n - 1].t - frames[0].t) : 30;
    return { fps, width: this.width, height: this.height, frames };
  }
}
