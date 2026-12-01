/**
 * From a video (file, sample or camera capture) to everything the swing result screen shows.
 * Browser only: it drives the pose runtime and video elements.
 */
import { analyzeSwing, sliceTrack, type PoseTrack, type SwingAnalysis, type SwingWindow } from "@/engine";
import type { ClipSource } from "@/pose/clipSource";
import { VideoClipSource } from "@/pose/clipSource";
import type { Backend } from "@/pose/runtime";

/** Clips longer than this are searched for swings first instead of being analysed as one swing. */
export const LONG_CLIP_S = 12;

export type SwingOrigin = "sample" | "file" | "camera";

export interface SwingResult {
  analysis: SwingAnalysis;
  source: ClipSource;
  title: string;
  origin: SwingOrigin;
  /** Frames where the model found a person, counted on the raw (unsmoothed) track. */
  detectedFrames: number;
  totalFrames: number;
  /** Rate the track was sampled at. */
  fps: number;
  /** False when the frame rate could not be measured and a default was assumed. */
  fpsMeasured: boolean;
  backend: Backend;
  /** The clip is known to be slowed down (sample metadata), independent of the tempo check. */
  knownSlowMotion: boolean;
}

export interface ClipContext {
  title: string;
  origin: SwingOrigin;
  backend: Backend;
  fpsMeasured: boolean;
  knownSlowMotion: boolean;
}

function countDetected(track: PoseTrack): number {
  return track.frames.reduce((n, f) => n + (f.ok ? 1 : 0), 0);
}

/** Analyse one swing (the whole track, or one window of it) from a video file. */
export function swingFromVideo(
  video: HTMLVideoElement,
  track: PoseTrack,
  window: SwingWindow | null,
  ctx: ClipContext,
): SwingResult {
  const part = window ? sliceTrack(track, window.start, window.end) : track;
  const analysis = analyzeSwing(part);
  return {
    ...ctx,
    analysis,
    source: new VideoClipSource(video, track.fps, window ? window.start : 0, part.frames.length),
    detectedFrames: countDetected(part),
    totalFrames: part.frames.length,
    fps: track.fps,
  };
}

/** Analyse a swing captured from the camera, replayed from the frames kept in the ring buffer. */
export function swingFromCapture(track: PoseTrack, source: ClipSource, ctx: ClipContext): SwingResult {
  return {
    ...ctx,
    analysis: analyzeSwing(track),
    source,
    detectedFrames: countDetected(track),
    totalFrames: track.frames.length,
    fps: track.fps,
  };
}

/** Index of the swing with the fastest hands, the default pick. */
export function strongestSwing(windows: readonly SwingWindow[]): number {
  let best = 0;
  windows.forEach((w, i) => {
    if (w.peakSpeed > windows[best].peakSpeed) best = i;
  });
  return best;
}
