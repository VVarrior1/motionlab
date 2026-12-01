"use client";

import { useEffect, useMemo, useRef } from "react";
import { LM, type PoseTrack, type SwingEvents } from "@/engine";
import type { ClipSource } from "@/pose/clipSource";
import { containRect, cssColor, drawSkeleton, drawSource, prepareCanvas, toCanvas } from "@/lib/draw";
import { useElementSize } from "@/lib/useElementSize";

interface Props {
  source: ClipSource;
  track: PoseTrack;
  events: SwingEvents;
  frame: number;
  /** During playback the source is already on `frame`; when paused the stage seeks it there first. */
  playing: boolean;
}

/** The video frame with the skeleton and the path the hands have travelled since address. */
export function SwingStage({ source, track, events, frame, playing }: Props) {
  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const size = useElementSize(boxRef);

  // Normalised midpoint of the wrists per frame: the grip, so "the hands".
  const hands = useMemo(
    () =>
      track.frames.map((f) =>
        f.ok
          ? { x: (f.img[LM.LEFT_WRIST].x + f.img[LM.RIGHT_WRIST].x) / 2, y: (f.img[LM.LEFT_WRIST].y + f.img[LM.RIGHT_WRIST].y) / 2 }
          : null,
      ),
    [track],
  );

  useEffect(() => {
    let cancelled = false;
    const draw = () => {
      const canvas = canvasRef.current;
      if (cancelled || !canvas || size.width === 0) return;
      const prepared = prepareCanvas(canvas);
      if (!prepared) return;
      const { ctx, w, h } = prepared;
      const rect = containRect(w, h, source.width, source.height);
      const image = source.image();
      if (image) drawSource(ctx, image, rect);
      else {
        ctx.fillStyle = cssColor("--color-faint", "#6f767e");
        ctx.font = "13px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("No picture kept for this frame", w / 2, h / 2);
      }

      const [address, , , , , , , finish] = events.frames;
      ctx.save();
      ctx.strokeStyle = cssColor("--color-ink", "#e9ebee");
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 1.5;
      ctx.lineJoin = "round";
      ctx.beginPath();
      let pen = false;
      for (let i = address; i <= Math.min(frame, finish); i++) {
        const p = hands[i];
        if (!p) {
          pen = false;
          continue;
        }
        const q = toCanvas(p, rect);
        if (pen) ctx.lineTo(q.x, q.y);
        else ctx.moveTo(q.x, q.y);
        pen = true;
      }
      ctx.stroke();
      ctx.restore();

      const f = track.frames[frame];
      if (f) drawSkeleton(ctx, f, rect, { color: cssColor("--color-signal", "#f2c14e"), width: 3 });
    };
    if (playing) draw();
    else void source.show(frame).then(draw);
    return () => {
      cancelled = true;
    };
  }, [source, track, events, frame, playing, hands, size]);

  return (
    <div
      ref={boxRef}
      className="relative max-h-[64vh] w-full overflow-hidden rounded-md bg-black"
      style={{ aspectRatio: `${source.width} / ${source.height}` }}
    >
      <canvas
        ref={canvasRef}
        className="absolute inset-0 h-full w-full"
        role="img"
        aria-label="Video frame with the detected skeleton and the hand path since address"
      />
    </div>
  );
}
