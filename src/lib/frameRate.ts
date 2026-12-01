/**
 * Frame-rate estimation from presented-frame timestamps.
 *
 * Browsers do not expose a video's frame rate, but requestVideoFrameCallback reports each
 * presented frame's media time. During a short playback some frames are dropped, so consecutive
 * deltas are whole multiples of the true frame duration. Dividing each delta by its multiple and
 * averaging recovers the duration; the result is then snapped to a standard rate when it is close.
 */

const STANDARD_RATES = [15, 23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 90, 100, 119.88, 120, 240];

/** Relative distance within which an estimate snaps to a standard rate. */
const SNAP_TOLERANCE = 0.01;

/** Highest rate the analyser samples at: beyond this, frames are taken every 1/60 s. */
export const MAX_SAMPLE_FPS = 60;

/** Fallback when no usable timestamps were collected (the commonest phone recording rate). */
export const FALLBACK_FPS = 30;

/**
 * Estimate frames per second from increasing media times (seconds) of presented frames.
 * Returns null when fewer than three distinct frames were seen.
 */
export function estimateFpsFromMediaTimes(mediaTimes: readonly number[]): number | null {
  const deltas: number[] = [];
  for (let i = 1; i < mediaTimes.length; i++) {
    const d = mediaTimes[i] - mediaTimes[i - 1];
    // Ignore repeats and backwards jumps (a loop or a seek during the probe).
    if (d > 1e-4) deltas.push(d);
  }
  if (deltas.length < 2) return null;
  const base = Math.min(...deltas);
  let total = 0;
  let frames = 0;
  for (const d of deltas) {
    const multiple = Math.max(1, Math.round(d / base));
    total += d;
    frames += multiple;
  }
  return snapFps(frames / total);
}

/** Snap to the nearest standard rate when within 1%, otherwise round to 0.01. */
export function snapFps(fps: number): number {
  let best = fps;
  let bestErr = Infinity;
  for (const r of STANDARD_RATES) {
    const err = Math.abs(fps - r) / r;
    if (err < bestErr) {
      bestErr = err;
      best = r;
    }
  }
  return bestErr <= SNAP_TOLERANCE ? best : Math.round(fps * 100) / 100;
}

/** The rate frames are sampled at for analysis: the video's own rate, capped at MAX_SAMPLE_FPS. */
export function samplingFps(videoFps: number): number {
  return Math.min(videoFps, MAX_SAMPLE_FPS);
}
