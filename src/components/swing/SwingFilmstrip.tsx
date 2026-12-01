"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { SWING_EVENTS, type PoseTrack, type SwingEvents } from "@/engine";
import type { ClipSource } from "@/pose/clipSource";
import { cssColor, drawSkeleton, drawSource, prepareCanvas, type FrameRect } from "@/lib/draw";
import { EVENT_LABELS } from "@/lib/swingDisplay";

interface Props {
  source: ClipSource;
  track: PoseTrack;
  events: SwingEvents;
  frame: number;
  onSeek: (frame: number) => void;
}

interface Crop {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Thumbnail aspect (width / height): a standing golfer is taller than wide. */
const THUMB_ASPECT = 3 / 4;

/**
 * One crop for all eight thumbnails, around the body in every event frame, so the thumbnails are
 * directly comparable (same scale, same place) and the golfer fills them.
 */
function bodyCrop(track: PoseTrack, frames: readonly number[]): Crop {
  const W = track.width;
  const H = track.height;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const i of frames) {
    const f = track.frames[i];
    if (!f?.ok) continue;
    for (const lm of f.img) {
      if (lm.v < 0.3) continue;
      x0 = Math.min(x0, lm.x * W);
      x1 = Math.max(x1, lm.x * W);
      y0 = Math.min(y0, lm.y * H);
      y1 = Math.max(y1, lm.y * H);
    }
  }
  if (!Number.isFinite(x0)) return { x: 0, y: 0, w: W, h: H };
  const pad = 0.12 * Math.max(x1 - x0, y1 - y0);
  let w = x1 - x0 + 2 * pad;
  let h = y1 - y0 + 2 * pad;
  if (w / h < THUMB_ASPECT) w = h * THUMB_ASPECT;
  else h = w / THUMB_ASPECT;
  w = Math.min(w, W);
  h = Math.min(h, H);
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  return {
    x: Math.min(Math.max(0, cx - w / 2), W - w),
    y: Math.min(Math.max(0, cy - h / 2), H - h),
    w,
    h,
  };
}

function Thumb({ image, track, frameIndex, crop }: { image: CanvasImageSource | null; track: PoseTrack; frameIndex: number; crop: Crop }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const prepared = prepareCanvas(canvas);
    if (!prepared) return;
    const { ctx, w, h } = prepared;
    const scale = Math.min(w / crop.w, h / crop.h);
    // The whole frame is placed so the crop lands in the canvas; the canvas edge does the clipping.
    const rect: FrameRect = {
      x: (w - crop.w * scale) / 2 - crop.x * scale,
      y: (h - crop.h * scale) / 2 - crop.y * scale,
      w: track.width * scale,
      h: track.height * scale,
      mirror: false,
    };
    if (image) drawSource(ctx, image, rect);
    drawSkeleton(ctx, track.frames[frameIndex], rect, { color: cssColor("--color-signal", "#f2c14e"), width: 4 });
  }, [image, track, frameIndex, crop]);
  return <canvas ref={ref} className="aspect-[3/4] w-full rounded-sm bg-black" aria-hidden />;
}

/** The eight event frames side by side. */
export function SwingFilmstrip({ source, track, events, frame, onSeek }: Props) {
  const [images, setImages] = useState<(CanvasImageSource | null)[] | null>(null);
  const crop = useMemo(() => bodyCrop(track, events.frames), [track, events]);

  useEffect(() => {
    let cancelled = false;
    source.capture(events.frames).then(
      (imgs) => {
        if (!cancelled) setImages(imgs);
      },
      () => {
        if (!cancelled) setImages(events.frames.map(() => null));
      },
    );
    return () => {
      cancelled = true;
    };
  }, [source, events]);

  const address = events.frames[0];
  return (
    <ol className="-mx-4 flex snap-x gap-2 overflow-x-auto px-4 pb-1 sm:mx-0 sm:grid sm:grid-cols-8 sm:overflow-visible sm:px-0">
      {SWING_EVENTS.map((name, i) => {
        const f = events.frames[i];
        const current = f === frame;
        const dt = (track.frames[f].t - track.frames[address].t) / 1000;
        return (
          <li key={name} className="w-[23%] shrink-0 snap-start sm:w-auto">
            <button
              type="button"
              onClick={() => onSeek(f)}
              aria-label={`${EVENT_LABELS[name]}, ${dt.toFixed(2)} seconds after address`}
              aria-current={current ? "true" : undefined}
              className={`block w-full rounded-[3px] border p-0.5 text-left ${current ? "border-signal" : "border-transparent hover:border-line"}`}
            >
              <Thumb image={images?.[i] ?? null} track={track} frameIndex={f} crop={crop} />
              <span className="mt-1 flex items-baseline justify-between gap-1 px-0.5 text-[12px]">
                <span className="truncate">
                  <span className="num text-faint">{i + 1}</span> {EVENT_LABELS[name]}
                </span>
              </span>
              <span className="num block px-0.5 text-[12px] text-faint">{dt >= 0 ? "+" : ""}{dt.toFixed(2)} s</span>
            </button>
          </li>
        );
      })}
    </ol>
  );
}
