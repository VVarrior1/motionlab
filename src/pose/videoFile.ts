/**
 * Frame-accurate pose extraction from a video file.
 *
 * Playing a video and analysing whatever frame is on screen gives a different track every run
 * (frames get skipped whenever inference is slower than playback). Instead the file is stepped
 * through by seeking to the middle of each frame, so every frame is analysed exactly once, in
 * order, with timestamps on the video's own timeline.
 */
import type { PoseFrame, PoseTrack } from "../engine/types";
import { estimateFpsFromMediaTimes, FALLBACK_FPS, samplingFps } from "../lib/frameRate";
import type { PoseRuntime } from "./runtime";

const SEEK_TIMEOUT_MS = 5000;
/** How long the frame-rate probe plays the clip for. */
const PROBE_MS = 700;

export class VideoDecodeError extends Error {}

/** A muted, inline video element with its first frame decoded. Not attached to the page. */
export function openVideo(src: string): Promise<HTMLVideoElement> {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  return new Promise((resolve, reject) => {
    const fail = () =>
      reject(new VideoDecodeError("This browser could not decode the video. Try an MP4 (H.264) file."));
    video.addEventListener("loadeddata", () => resolve(video), { once: true });
    video.addEventListener("error", fail, { once: true });
    video.src = src;
  });
}

function waitFor(video: HTMLVideoElement, event: string, timeoutMs: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      video.removeEventListener(event, done);
      reject(new VideoDecodeError(`The video stopped responding while seeking (${event}).`));
    }, timeoutMs);
    function done() {
      window.clearTimeout(timer);
      resolve();
    }
    video.addEventListener(event, done, { once: true });
  });
}

export interface FrameRateEstimate {
  fps: number;
  /** False when the browser gave no frame timestamps and the fallback rate was used. */
  measured: boolean;
}

/**
 * Estimate the file's frame rate by playing it briefly and reading the media time of each
 * presented frame. Leaves the video paused at the start.
 */
export async function probeFrameRate(video: HTMLVideoElement): Promise<FrameRateEstimate> {
  if (typeof video.requestVideoFrameCallback !== "function") return { fps: FALLBACK_FPS, measured: false };
  const times: number[] = [];
  await new Promise<void>((resolve) => {
    let handle = 0;
    let finished = false;
    const stopAt = performance.now() + PROBE_MS;
    const finish = () => {
      if (finished) return;
      finished = true;
      video.cancelVideoFrameCallback(handle);
      video.pause();
      resolve();
    };
    const onFrame: VideoFrameRequestCallback = (now, meta) => {
      if (finished) return;
      times.push(meta.mediaTime);
      if (now >= stopAt || times.length >= 40) finish();
      else handle = video.requestVideoFrameCallback(onFrame);
    };
    handle = video.requestVideoFrameCallback(onFrame);
    video.addEventListener("ended", finish, { once: true });
    video.play().catch(finish);
    // A clip shorter than the probe, or a stalled decoder, must not hang the analysis.
    window.setTimeout(finish, PROBE_MS * 3);
  });
  await seekToTime(video, 0);
  const fps = estimateFpsFromMediaTimes(times);
  return fps === null ? { fps: FALLBACK_FPS, measured: false } : { fps, measured: true };
}

async function seekToTime(video: HTMLVideoElement, seconds: number): Promise<void> {
  if (Math.abs(video.currentTime - seconds) < 1e-6 && !video.seeking) return;
  const seeked = waitFor(video, "seeked", SEEK_TIMEOUT_MS);
  video.currentTime = seconds;
  await seeked;
}

/** Show frame `k` (sampled at `fps`). Seeks to the middle of the frame so rounding never lands on its neighbour. */
export function seekFrame(video: HTMLVideoElement, k: number, fps: number): Promise<void> {
  return seekToTime(video, Math.min((k + 0.5) / fps, Math.max(0, video.duration - 1e-3)));
}

/** Frame index of a media time (seconds) when sampling at `fps`. */
export function frameAt(mediaTime: number, fps: number): number {
  return Math.floor(mediaTime * fps + 1e-3);
}

/** Number of whole frames in the clip when sampled at `fps`. */
export function frameCount(video: HTMLVideoElement, fps: number): number {
  return Math.max(1, Math.floor(video.duration * fps + 1e-6));
}

export interface ExtractOptions {
  /** Called after every frame, for progress and the live skeleton preview. */
  onFrame?: (k: number, total: number, frame: PoseFrame, inferenceMs: number) => void;
  signal?: AbortSignal;
}

export interface ExtractedTrack {
  track: PoseTrack;
  /** The video's own rate (the track's rate is this, capped at 60). */
  videoFps: number;
  fpsMeasured: boolean;
  /** Per-frame inference time (ms). */
  inferenceMs: number[];
}

/** Run pose on every frame of the video, in order. */
export async function extractPoseTrack(
  video: HTMLVideoElement,
  runtime: PoseRuntime,
  options: ExtractOptions = {},
): Promise<ExtractedTrack> {
  const { fps: videoFps, measured } = await probeFrameRate(video);
  const fps = samplingFps(videoFps);
  const total = frameCount(video, fps);
  const frames: PoseFrame[] = [];
  const inferenceMs: number[] = [];
  for (let k = 0; k < total; k++) {
    options.signal?.throwIfAborted();
    await seekFrame(video, k, fps);
    const { frame, ms } = runtime.detect(video, (k * 1000) / fps);
    frames.push(frame);
    inferenceMs.push(ms);
    options.onFrame?.(k, total, frame, ms);
  }
  return {
    track: { fps, width: video.videoWidth, height: video.videoHeight, frames },
    videoFps,
    fpsMeasured: measured,
    inferenceMs,
  };
}
