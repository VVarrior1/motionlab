/**
 * Live pose on a playing video element (a camera stream or a sample clip played in real time).
 * Each newly presented frame is analysed once; when inference is slower than the video, frames
 * in between are skipped, exactly as they would be for a live camera.
 */
import type { PoseFrame } from "../engine/types";
import { RateMeter } from "../lib/stats";
import type { PoseRuntime } from "./runtime";

export interface LiveTick {
  frame: PoseFrame;
  inferenceMs: number;
  /** Frames analysed per second over the last second (null while warming up). */
  fps: number | null;
}

export interface LiveFeedOptions {
  /**
   * 'media': timestamps from the video's own timeline (sample clips, so times match the file).
   * 'wall':  milliseconds since the feed started (camera streams).
   */
  clock: "media" | "wall";
}

/** Start analysing; returns a function that stops the loop. */
export function startLiveFeed(
  video: HTMLVideoElement,
  runtime: PoseRuntime,
  onTick: (tick: LiveTick) => void,
  { clock }: LiveFeedOptions,
): () => void {
  const meter = new RateMeter(1000);
  const start = performance.now();
  let lastT = -Infinity;
  let stopped = false;
  let handle = 0;
  const useVfc = typeof video.requestVideoFrameCallback === "function";

  const process = (mediaTime: number) => {
    if (video.readyState < 2) return;
    const now = performance.now();
    const t = clock === "media" ? mediaTime * 1000 : now - start;
    if (t <= lastT) return;
    lastT = t;
    const { frame, ms } = runtime.detect(video, t);
    meter.tick(performance.now());
    onTick({ frame, inferenceMs: ms, fps: meter.rate });
  };

  const loop = () => {
    if (stopped) return;
    if (useVfc) {
      handle = video.requestVideoFrameCallback((_now, meta) => {
        process(meta.mediaTime);
        loop();
      });
    } else {
      // Without frame callbacks, poll once per display frame and skip repeats of the same media time.
      handle = requestAnimationFrame(() => {
        process(video.currentTime);
        loop();
      });
    }
  };
  loop();

  return () => {
    stopped = true;
    if (useVfc) video.cancelVideoFrameCallback(handle);
    else cancelAnimationFrame(handle);
  };
}
