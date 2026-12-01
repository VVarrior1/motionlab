/**
 * Canvas drawing shared by every view that shows a pose: DPR-correct sizing, fitting a source
 * frame into a box, and the skeleton itself.
 */
import { LM, type Landmark, type PoseFrame } from "@/engine";
import type { Point } from "./arc";

/** Where a source frame lands on the canvas, in CSS pixels. */
export interface FrameRect {
  x: number;
  y: number;
  w: number;
  h: number;
  /** Draw the frame mirrored (front camera preview). */
  mirror: boolean;
}

/**
 * Resize a canvas's backing store to its CSS size times devicePixelRatio and scale the context,
 * so everything after this is drawn in CSS pixels and stays sharp on DPR 2-3 screens.
 */
export function prepareCanvas(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } | null {
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** Largest rect with the source's aspect ratio that fits the box, centred (letterboxed). */
export function containRect(boxW: number, boxH: number, srcW: number, srcH: number, mirror = false): FrameRect {
  const scale = Math.min(boxW / srcW, boxH / srcH);
  const w = srcW * scale;
  const h = srcH * scale;
  return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h, mirror };
}

/** Normalised image landmark -> canvas point inside `rect`. */
export function toCanvas(lm: Pick<Landmark, "x" | "y">, rect: FrameRect): Point {
  const x = rect.mirror ? 1 - lm.x : lm.x;
  return { x: rect.x + x * rect.w, y: rect.y + lm.y * rect.h };
}

export function drawSource(ctx: CanvasRenderingContext2D, source: CanvasImageSource, rect: FrameRect): void {
  ctx.save();
  if (rect.mirror) {
    ctx.translate(rect.x + rect.w, rect.y);
    ctx.scale(-1, 1);
    ctx.drawImage(source, 0, 0, rect.w, rect.h);
  } else {
    ctx.drawImage(source, rect.x, rect.y, rect.w, rect.h);
  }
  ctx.restore();
}

/** Body bones (BlazePose). The face is reduced to the nose: its landmarks add clutter, not information. */
const BONES: readonly [number, number][] = [
  [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER],
  [LM.LEFT_SHOULDER, LM.LEFT_ELBOW], [LM.LEFT_ELBOW, LM.LEFT_WRIST], [LM.LEFT_WRIST, LM.LEFT_INDEX],
  [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW], [LM.RIGHT_ELBOW, LM.RIGHT_WRIST], [LM.RIGHT_WRIST, LM.RIGHT_INDEX],
  [LM.LEFT_SHOULDER, LM.LEFT_HIP], [LM.RIGHT_SHOULDER, LM.RIGHT_HIP], [LM.LEFT_HIP, LM.RIGHT_HIP],
  [LM.LEFT_HIP, LM.LEFT_KNEE], [LM.LEFT_KNEE, LM.LEFT_ANKLE], [LM.LEFT_ANKLE, LM.LEFT_HEEL],
  [LM.LEFT_HEEL, LM.LEFT_FOOT_INDEX], [LM.LEFT_ANKLE, LM.LEFT_FOOT_INDEX],
  [LM.RIGHT_HIP, LM.RIGHT_KNEE], [LM.RIGHT_KNEE, LM.RIGHT_ANKLE], [LM.RIGHT_ANKLE, LM.RIGHT_HEEL],
  [LM.RIGHT_HEEL, LM.RIGHT_FOOT_INDEX], [LM.RIGHT_ANKLE, LM.RIGHT_FOOT_INDEX],
];

const JOINTS: readonly number[] = [
  LM.NOSE, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_WRIST,
  LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE, LM.LEFT_ANKLE, LM.RIGHT_ANKLE,
];

/** Landmarks the model is less sure of than this are not drawn. */
const MIN_DRAW_VISIBILITY = 0.3;

export interface SkeletonStyle {
  color: string;
  /** Line width in CSS pixels at a 720 px tall frame; scaled with the frame so thumbnails stay light. */
  width: number;
}

export function drawSkeleton(ctx: CanvasRenderingContext2D, frame: PoseFrame, rect: FrameRect, style: SkeletonStyle): void {
  if (!frame.ok) return;
  const lw = Math.max(1, (style.width * rect.h) / 720 + 0.75);
  ctx.save();
  ctx.lineCap = "round";
  ctx.strokeStyle = style.color;
  ctx.fillStyle = style.color;
  ctx.lineWidth = lw;
  for (const [a, b] of BONES) {
    const v = Math.min(frame.img[a].v, frame.img[b].v);
    if (v < MIN_DRAW_VISIBILITY) continue;
    // Fade uncertain bones instead of hiding them outright, so occlusion reads as uncertainty.
    ctx.globalAlpha = 0.35 + 0.65 * v;
    const p = toCanvas(frame.img[a], rect);
    const q = toCanvas(frame.img[b], rect);
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.lineTo(q.x, q.y);
    ctx.stroke();
  }
  for (const i of JOINTS) {
    const lm = frame.img[i];
    if (lm.v < MIN_DRAW_VISIBILITY) continue;
    ctx.globalAlpha = 0.35 + 0.65 * lm.v;
    const p = toCanvas(lm, rect);
    ctx.beginPath();
    ctx.arc(p.x, p.y, lw * 1.25, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Draw a live video frame with its skeleton, filling the canvas (letterboxed). Returns the frame
 * rect and context so callers can add their own overlay on top.
 */
export function paintLive(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  frame: PoseFrame | null,
  mirror: boolean,
): { ctx: CanvasRenderingContext2D; rect: FrameRect } | null {
  if (!video.videoWidth) return null;
  const prepared = prepareCanvas(canvas);
  if (!prepared) return null;
  const { ctx, w, h } = prepared;
  const rect = containRect(w, h, video.videoWidth, video.videoHeight, mirror);
  drawSource(ctx, video, rect);
  if (frame) drawSkeleton(ctx, frame, rect, { color: cssColor("--color-signal", "#f2c14e"), width: 3 });
  return { ctx, rect };
}

/** Reads a colour token from the page's CSS so canvas drawing follows the same palette. */
export function cssColor(name: string, fallback: string): string {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}
