import { describe, expect, it } from "vitest";
import { jointArc } from "./arc";

const deg = (rad: number) => (Math.abs(rad) * 180) / Math.PI;

describe("jointArc", () => {
  it("sweeps the inner angle for 'angle' (arm 90 degrees from the trunk)", () => {
    const hip = { x: 0, y: 100 };
    const shoulder = { x: 0, y: 0 };
    const elbow = { x: 80, y: 0 };
    const arc = jointArc(hip, shoulder, elbow, "angle");
    expect(deg(arc!.sweep)).toBeCloseTo(90, 6);
  });

  it("sweeps the flexion for '180-minus': zero for a straight knee, 90 for a right angle", () => {
    const hip = { x: 0, y: 0 };
    const knee = { x: 0, y: 100 };
    expect(deg(jointArc(hip, knee, { x: 0, y: 200 }, "180-minus")!.sweep)).toBeCloseTo(0, 6);
    expect(deg(jointArc(hip, knee, { x: -100, y: 100 }, "180-minus")!.sweep)).toBeCloseTo(90, 6);
  });

  it("sweeps the abduction for 'minus-90' on the side the leg moves to", () => {
    const otherHip = { x: -50, y: 0 };
    const hip = { x: 50, y: 0 };
    const knee = { x: 50 + 100 * Math.sin(Math.PI / 6), y: 100 * Math.cos(Math.PI / 6) };
    expect(deg(jointArc(otherHip, hip, knee, "minus-90")!.sweep)).toBeCloseTo(30, 6);
  });

  it("keeps the same size when the picture is mirrored", () => {
    const flip = (p: { x: number; y: number }) => ({ x: -p.x, y: p.y });
    const a = { x: 0, y: 100 }, b = { x: 0, y: 0 }, c = { x: 70, y: -40 };
    const direct = jointArc(a, b, c, "angle")!;
    const mirrored = jointArc(flip(a), flip(b), flip(c), "angle")!;
    expect(deg(mirrored.sweep)).toBeCloseTo(deg(direct.sweep), 6);
    expect(Math.sign(mirrored.sweep)).toBe(-Math.sign(direct.sweep));
  });

  it("returns null for a degenerate limb", () => {
    expect(jointArc({ x: 0, y: 0 }, { x: 0, y: 0 }, { x: 1, y: 0 }, "angle")).toBeNull();
  });
});
