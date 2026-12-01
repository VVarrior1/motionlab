/**
 * The last few seconds of camera frames, downscaled, so a swing captured from the live feed can
 * be replayed and scrubbed like a file. Pose runs on the full-resolution frame; only the picture
 * kept for replay is small (a 480x270 RGBA frame is about 0.5 MB, so 6 s at 30 fps is about 95 MB).
 */

const MAX_WIDTH = 480;

interface Entry {
  t: number;
  bitmap: ImageBitmap;
}

export class FrameRing {
  private entries: Entry[] = [];

  constructor(private readonly keepMs = 6000) {}

  /** Snapshot the video's current frame under timestamp `t`. */
  async push(video: HTMLVideoElement, t: number): Promise<void> {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (!w || !h) return;
    const scale = Math.min(1, MAX_WIDTH / w);
    // createImageBitmap copies the frame on the call, so later frames cannot leak into this one.
    const bitmap = await createImageBitmap(video, {
      resizeWidth: Math.round(w * scale),
      resizeHeight: Math.round(h * scale),
      resizeQuality: "medium",
    });
    this.entries.push({ t, bitmap });
    this.entries.sort((a, b) => a.t - b.t);
    while (this.entries.length && this.entries[0].t < t - this.keepMs) this.entries.shift()?.bitmap.close();
  }

  /**
   * Remove and return the bitmaps for these timestamps (null where none was kept). The caller
   * owns the returned bitmaps and must close them.
   */
  take(times: readonly number[]): (ImageBitmap | null)[] {
    const byT = new Map(this.entries.map((e) => [e.t, e]));
    const out = times.map((t) => byT.get(t)?.bitmap ?? null);
    const taken = new Set(out);
    this.entries = this.entries.filter((e) => !taken.has(e.bitmap));
    return out;
  }

  clear(): void {
    for (const e of this.entries) e.bitmap.close();
    this.entries = [];
  }
}
