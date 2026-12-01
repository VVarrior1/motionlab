import { describe, expect, it } from "vitest";
import { LM, type Landmark } from "./types";
import {
  inclination2D, inclination3D, jointAngle2D, jointAngle3D, lineYaw, pixelsPerMetre, shoulderWidthWorld, wrapDeg,
} from "./geometry";
import { BODY, DEFAULT_CAMERA, neutralPose, renderPose } from "./testing/synth";

const lm = (x: number, y: number, z = 0): Landmark => ({ x, y, z, v: 1 });

describe("jointAngle2D", () => {
  it("measures in pixels, not normalised units, on a non-square frame", () => {
    // In a 1280x720 frame, 0.1 of the width and 0.1·1280/720 of the height are both 128 px, so
    // the diagonal is at 45° to the horizontal.
    const a = lm(0.6, 0.5);
    const b = lm(0.5, 0.5);
    const c = lm(0.6, 0.5 - (0.1 * 1280) / 720);
    expect(jointAngle2D(a, b, c, 1280, 720)).toBeCloseTo(45, 6);
    // Treating normalised units as square would report atan(1.78) ≈ 60.6°.
    expect(jointAngle2D(a, b, c, 1, 1)).toBeCloseTo(60.64, 1);
  });

  it("returns NaN for a degenerate segment", () => {
    expect(jointAngle2D(lm(0.5, 0.5), lm(0.5, 0.5), lm(0.2, 0.1), 100, 100)).toBeNaN();
  });
});

describe("jointAngle3D and inclinations", () => {
  it("measures 3D angles independent of orientation", () => {
    expect(jointAngle3D({ x: 1, y: 0, z: 0 }, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 })).toBeCloseTo(90, 9);
    expect(jointAngle3D({ x: 1, y: 1, z: 0 }, { x: 0, y: 0, z: 0 }, { x: 2, y: 2, z: 0 })).toBeCloseTo(0, 5);
  });

  it("signs image inclination toward image right and measures 3D inclination from up", () => {
    expect(inclination2D(lm(0.5, 0.5), lm(0.6, 0.4), 100, 100)).toBeCloseTo(45, 9);
    expect(inclination2D(lm(0.5, 0.5), lm(0.4, 0.4), 100, 100)).toBeCloseTo(-45, 9);
    // World y points down, so "up" is -y.
    expect(inclination3D({ x: 0, y: 0, z: 0 }, { x: 0, y: -1, z: 1 })).toBeCloseTo(45, 9);
  });
});

describe("lineYaw", () => {
  it("turns with the body about vertical and wraps across ±180", () => {
    for (const turn of [-120, -45, 0, 30, 90, 170]) {
      const p = neutralPose();
      p.pelvisTurn = turn;
      const f = renderPose(p, 0);
      const p0 = renderPose(neutralPose(), 0);
      const yaw = (fr: typeof f) => lineYaw(fr.world[LM.LEFT_HIP], fr.world[LM.RIGHT_HIP]);
      expect(wrapDeg(yaw(f) - yaw(p0))).toBeCloseTo(turn, 6);
    }
  });

  it("wrapDeg maps into (-180, 180]", () => {
    expect(wrapDeg(190)).toBe(-170);
    expect(wrapDeg(-180)).toBe(180);
    expect(wrapDeg(540)).toBe(180);
  });
});

describe("pixelsPerMetre", () => {
  it("recovers the camera scale from image and world landmarks, front-on and side-on", () => {
    const expected = DEFAULT_CAMERA.heightPerMetre * DEFAULT_CAMERA.height;
    for (const facing of [0, 90]) {
      const p = neutralPose();
      p.facing = facing;
      p.trunkBend = 40;
      const f = renderPose(p, 0);
      expect(pixelsPerMetre(f, DEFAULT_CAMERA.width, DEFAULT_CAMERA.height)).toBeCloseTo(expected, 6);
      expect(shoulderWidthWorld(f)).toBeCloseTo(BODY.shoulderWidth, 9);
    }
  });
});
