/**
 * The picture behind an analysed swing, indexed like its PoseTrack: either the video file it came
 * from, or the frames kept from the camera. The result screen draws and plays both the same way.
 */
import { frameAt, openVideo, seekFrame } from "./videoFile";

export interface ClipSource {
  readonly width: number;
  readonly height: number;
  /** Make frame `i` of the track the current image. */
  show(i: number): Promise<void>;
  /** The current image, or null when none is available for this frame. */
  image(): CanvasImageSource | null;
  /**
   * Play from frame `from` to `to` at `rate` x real speed, calling `onFrame` with each frame index
   * as it is shown. Returns a function that stops playback.
   */
  play(from: number, to: number, rate: number, onFrame: (i: number) => void, onEnd: () => void): () => void;
  /** Images for a few frames (thumbnails), without disturbing the current image. */
  capture(indices: readonly number[]): Promise<(CanvasImageSource | null)[]>;
  dispose(): void;
}

/**
 * A video file analysed at `fps`; track frame i is video frame `offset + i` (offset is non-zero
 * when the swing was cut out of a longer recording).
 */
export class VideoClipSource implements ClipSource {
  readonly width: number;
  readonly height: number;
  private target = 0;
  private draining: Promise<void> | null = null;

  constructor(
    readonly video: HTMLVideoElement,
    private readonly fps: number,
    private readonly offset: number,
    private readonly frameCount: number,
  ) {
    this.width = video.videoWidth;
    this.height = video.videoHeight;
  }

  /**
   * Seeks are serialised and coalesced: while one is in flight only the latest requested frame is
   * kept, so dragging the scrubber never queues up a backlog of stale seeks.
   */
  show(i: number): Promise<void> {
    this.target = i;
    this.draining ??= this.drain();
    return this.draining;
  }

  private async drain(): Promise<void> {
    let shown = -1;
    while (shown !== this.target) {
      const want = this.target;
      try {
        await seekFrame(this.video, this.offset + want, this.fps);
      } catch {
        // A failed seek leaves the previous picture up; the next request tries again.
      }
      shown = want;
    }
    this.draining = null;
  }

  image(): CanvasImageSource {
    return this.video;
  }

  play(from: number, to: number, rate: number, onFrame: (i: number) => void, onEnd: () => void): () => void {
    const v = this.video;
    let stopped = false;
    let handle = 0;
    const last = Math.min(to, this.frameCount - 1);
    const stop = () => {
      stopped = true;
      if (typeof v.cancelVideoFrameCallback === "function") v.cancelVideoFrameCallback(handle);
      else cancelAnimationFrame(handle);
      v.pause();
    };
    const report = (mediaTime: number) => {
      const i = frameAt(mediaTime, this.fps) - this.offset;
      if (i >= last || v.ended) {
        onFrame(last);
        stop();
        onEnd();
        return false;
      }
      onFrame(Math.max(0, i));
      return true;
    };
    const loop = () => {
      if (stopped) return;
      if (typeof v.requestVideoFrameCallback === "function") {
        handle = v.requestVideoFrameCallback((_n, meta) => {
          if (!stopped && report(meta.mediaTime)) loop();
        });
      } else {
        handle = requestAnimationFrame(() => {
          if (!stopped && report(v.currentTime)) loop();
        });
      }
    };
    void this.show(from).then(() => {
      if (stopped) return;
      v.playbackRate = rate;
      loop();
      v.play().catch(() => {
        stop();
        onEnd();
      });
    });
    return stop;
  }

  async capture(indices: readonly number[]): Promise<(CanvasImageSource | null)[]> {
    // A second element, so the stage keeps its frame while thumbnails are taken.
    const probe = await openVideo(this.video.currentSrc || this.video.src);
    const out: (CanvasImageSource | null)[] = [];
    for (const i of indices) {
      await seekFrame(probe, this.offset + i, this.fps);
      // Canvases rather than ImageBitmaps: they are garbage-collected, so nobody has to close them.
      const canvas = document.createElement("canvas");
      canvas.width = probe.videoWidth;
      canvas.height = probe.videoHeight;
      canvas.getContext("2d")?.drawImage(probe, 0, 0);
      out.push(canvas);
    }
    probe.removeAttribute("src");
    probe.load();
    return out;
  }

  dispose(): void {
    this.video.pause();
  }
}

/** Frames kept from the camera, one (or null) per track frame, with the track's timestamps. */
export class FramesClipSource implements ClipSource {
  readonly width: number;
  readonly height: number;
  private current = 0;

  constructor(
    private readonly frames: (ImageBitmap | null)[],
    private readonly times: readonly number[],
    width: number,
    height: number,
  ) {
    this.width = width;
    this.height = height;
  }

  show(i: number): Promise<void> {
    this.current = i;
    return Promise.resolve();
  }

  image(): CanvasImageSource | null {
    return this.frames[this.current] ?? null;
  }

  play(from: number, to: number, rate: number, onFrame: (i: number) => void, onEnd: () => void): () => void {
    let stopped = false;
    let handle = 0;
    const startWall = performance.now();
    const startT = this.times[from];
    const tick = () => {
      if (stopped) return;
      const t = startT + (performance.now() - startWall) * rate;
      // Camera frames are not evenly spaced, so playback follows their timestamps, not their indices.
      let i = this.current;
      while (i < to && this.times[i + 1] <= t) i++;
      this.current = i;
      onFrame(i);
      if (i >= to) {
        stopped = true;
        onEnd();
        return;
      }
      handle = requestAnimationFrame(tick);
    };
    this.current = from;
    handle = requestAnimationFrame(tick);
    return () => {
      stopped = true;
      cancelAnimationFrame(handle);
    };
  }

  capture(indices: readonly number[]): Promise<(CanvasImageSource | null)[]> {
    return Promise.resolve(indices.map((i) => this.frames[i] ?? null));
  }

  dispose(): void {
    for (const f of this.frames) f?.close();
  }
}
