import { describe, expect, it } from "vitest";
import { emptyFrame, toPoseFrame } from "./toPoseFrame";

const lms = (n: number, vis: number) => Array.from({ length: n }, (_, i) => ({ x: i / 100, y: 0.5, z: -0.1, visibility: vis }));

describe("toPoseFrame", () => {
  it("copies the first pose and the image visibility into world landmarks", () => {
    const world = lms(33, 0.1);
    const f = toPoseFrame({ landmarks: [lms(33, 0.9)], worldLandmarks: [world] }, 40);
    expect(f.ok).toBe(true);
    expect(f.t).toBe(40);
    expect(f.img[12]).toEqual({ x: 0.12, y: 0.5, z: -0.1, v: 0.9 });
    expect(f.world[12].v).toBe(0.9);
  });

  it("returns an empty frame when no person was found", () => {
    const f = toPoseFrame({ landmarks: [], worldLandmarks: [] }, 7);
    expect(f).toEqual(emptyFrame(7));
    expect(f.img).toHaveLength(33);
    expect(f.ok).toBe(false);
  });
});
