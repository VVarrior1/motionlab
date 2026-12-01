/** Draws the measured joint angle on the body: an arc at the joint and the live value beside it. */
import { SIDES, type Movement, type PoseFrame, type Side } from "@/engine";
import { jointArc } from "./arc";
import { cssColor, toCanvas, type FrameRect } from "./draw";

/** Landmarks this unsure are not used for the arc (matches the engine's angle threshold). */
const MIN_VISIBILITY = 0.5;

export function drawAngleArcs(
  ctx: CanvasRenderingContext2D,
  frame: PoseFrame,
  rect: FrameRect,
  movement: Movement,
  angles: Record<Side, number | null>,
): void {
  if (!frame.ok) return;
  const signal = cssColor("--color-signal", "#f2c14e");
  const ink = cssColor("--color-ink", "#e9ebee");
  const canvasBg = cssColor("--color-canvas", "#16181b");
  const radius = Math.max(16, rect.h * 0.06);
  for (const side of SIDES) {
    const value = angles[side];
    if (value === null) continue;
    const [ia, ib, ic] = movement.angle.points[side];
    const lms = [frame.img[ia], frame.img[ib], frame.img[ic]];
    if (lms.some((l) => l.v < MIN_VISIBILITY)) continue;
    const [a, b, c] = lms.map((l) => toCanvas(l, rect));
    const arc = jointArc(a, b, c, movement.angle.transform);
    if (!arc) continue;

    ctx.save();
    ctx.fillStyle = signal;
    ctx.globalAlpha = 0.22;
    ctx.beginPath();
    ctx.moveTo(b.x, b.y);
    ctx.arc(b.x, b.y, radius, arc.start, arc.start + arc.sweep, arc.sweep < 0);
    ctx.closePath();
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = signal;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(b.x, b.y, radius, arc.start, arc.start + arc.sweep, arc.sweep < 0);
    ctx.stroke();

    // Label on the far side of the arc's bisector, so it never sits on the limb.
    const mid = arc.start + arc.sweep / 2;
    const lx = b.x + Math.cos(mid) * (radius + 22);
    const ly = b.y + Math.sin(mid) * (radius + 22);
    const text = `${Math.round(value)}°`;
    ctx.font = `600 ${Math.round(Math.max(13, rect.h * 0.028))}px ${getComputedStyle(document.body).fontFamily}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const w = ctx.measureText(text).width + 10;
    const h = Math.max(13, rect.h * 0.028) + 8;
    ctx.fillStyle = canvasBg;
    ctx.globalAlpha = 0.8;
    ctx.fillRect(lx - w / 2, ly - h / 2, w, h);
    ctx.globalAlpha = 1;
    ctx.fillStyle = ink;
    ctx.fillText(text, lx, ly + 1);
    ctx.restore();
  }
}
