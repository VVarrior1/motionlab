import { describe, expect, it } from "vitest";
import { median, percentile, RateMeter } from "./stats";

describe("percentile", () => {
  it("interpolates between order statistics", () => {
    expect(median([5, 1, 3])).toBe(3);
    expect(median([1, 2, 3, 4])).toBe(2.5);
    expect(percentile([0, 10], 95)).toBeCloseTo(9.5, 9);
    expect(percentile([], 50)).toBeNaN();
  });
});

describe("RateMeter", () => {
  it("measures 30 events per second and forgets old ones", () => {
    const m = new RateMeter(1000);
    expect(m.rate).toBeNull();
    for (let i = 0; i <= 60; i++) m.tick(i * (1000 / 30));
    expect(m.rate).toBeCloseTo(30, 6);
    m.tick(5000);
    expect(m.rate).toBeNull();
  });
});
