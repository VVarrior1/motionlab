/**
 * Geometry for drawing a joint angle as an arc on the body.
 *
 * The engine reports clinical angles, which are not always the inner angle at the joint: knee and
 * elbow flexion are measured from the straight limb, hip abduction from the perpendicular to the
 * pelvis line. The arc is drawn between the two directions the clinical angle is measured between,
 * so its sweep on screen matches the number printed next to it (for movements measured in 2D).
 */
import type { AngleSpec } from "@/engine";

export interface Point {
  x: number;
  y: number;
}

export interface ArcGeometry {
  /** Canvas angle (radians, y down) where the arc starts. */
  start: number;
  /** Signed sweep in radians, |sweep| <= PI. Negative sweeps run anticlockwise on screen. */
  sweep: number;
}

const sub = (a: Point, b: Point): Point => ({ x: a.x - b.x, y: a.y - b.y });
const dot = (a: Point, b: Point) => a.x * b.x + a.y * b.y;

/** Arc for the clinical angle at B of the landmark triple A-B-C, in screen coordinates. */
export function jointArc(a: Point, b: Point, c: Point, transform: AngleSpec["transform"]): ArcGeometry | null {
  const toC = sub(c, b);
  let from: Point;
  switch (transform) {
    case "angle":
      from = sub(a, b);
      break;
    case "180-minus":
      // Measured from the straight-limb continuation of A -> B.
      from = sub(b, a);
      break;
    case "minus-90": {
      // Measured from the perpendicular to B -> A on the side the limb moves to.
      const ba = sub(a, b);
      const p1 = { x: -ba.y, y: ba.x };
      const p2 = { x: ba.y, y: -ba.x };
      from = dot(p1, toC) >= dot(p2, toC) ? p1 : p2;
      break;
    }
  }
  if (Math.hypot(from.x, from.y) < 1e-6 || Math.hypot(toC.x, toC.y) < 1e-6) return null;
  const start = Math.atan2(from.y, from.x);
  const end = Math.atan2(toC.y, toC.x);
  let sweep = end - start;
  while (sweep > Math.PI) sweep -= 2 * Math.PI;
  while (sweep < -Math.PI) sweep += 2 * Math.PI;
  return { start, sweep };
}
