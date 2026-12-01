import { describe, expect, it } from "vitest";
import { estimateFpsFromMediaTimes, samplingFps, snapFps } from "./frameRate";

const times = (fps: number, indices: number[]) => indices.map((k) => k / fps);

describe("estimateFpsFromMediaTimes", () => {
  it("recovers 29.97 fps from consecutive frames", () => {
    expect(estimateFpsFromMediaTimes(times(29.97, [0, 1, 2, 3, 4, 5, 6]))).toBe(29.97);
  });

  it("recovers the rate when frames were dropped during the probe", () => {
    expect(estimateFpsFromMediaTimes(times(60, [0, 1, 3, 4, 7, 8, 9, 12]))).toBe(60);
  });

  it("ignores repeated frames and a backwards jump", () => {
    expect(estimateFpsFromMediaTimes([...times(25, [0, 1, 1, 2, 3]), 0, ...times(25, [1, 2])])).toBe(25);
  });

  it("returns null with too few frames", () => {
    expect(estimateFpsFromMediaTimes([0, 0.033])).toBeNull();
  });
});

describe("snapFps", () => {
  it("snaps within 1% and leaves odd rates alone", () => {
    expect(snapFps(30.1)).toBe(30);
    expect(snapFps(59.5)).toBe(59.94);
    expect(snapFps(15.004)).toBe(15);
    expect(snapFps(37.3)).toBe(37.3);
  });
});

describe("samplingFps", () => {
  it("caps high-speed footage at 60", () => {
    expect(samplingFps(240)).toBe(60);
    expect(samplingFps(29.97)).toBe(29.97);
  });
});
