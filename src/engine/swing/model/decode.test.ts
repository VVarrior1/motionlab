import { describe, expect, it } from "vitest";
import { decodeArgmax, decodeOrdered, logSoftmaxOverTime } from "./decode";

/** Exhaustive search over all ordered assignments, for checking the DP on small inputs. */
function bruteForceOrdered(logp: Float64Array, events: number, T: number, minGap: number): number {
  let best = -Infinity;
  const rec = (e: number, from: number, acc: number) => {
    if (e === events) {
      best = Math.max(best, acc);
      return;
    }
    for (let t = from; t < T; t++) rec(e + 1, t + minGap, acc + logp[e * T + t]);
  };
  rec(0, 0, 0);
  return best;
}

function seededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

describe("logSoftmaxOverTime", () => {
  it("normalises each event row over time", () => {
    const logp = logSoftmaxOverTime(Float32Array.from([1, 2, 3, 0, 0, 0]), 2, 3);
    for (let e = 0; e < 2; e++) {
      const sum = [0, 1, 2].reduce((s, t) => s + Math.exp(logp[e * 3 + t]), 0);
      expect(sum).toBeCloseTo(1, 12);
    }
    expect(Math.exp(logp[3])).toBeCloseTo(1 / 3, 12);
  });
});

describe("decodeArgmax", () => {
  it("picks each event's best frame independently, even out of order", () => {
    // Event 0 peaks at frame 3, event 1 at frame 1.
    const logp = Float64Array.from([-5, -4, -3, -1, -9, -1, -9, -9]);
    expect(decodeArgmax(logp, 2, 4)).toEqual([3, 1]);
  });
});

describe("decodeOrdered", () => {
  it("restores order when independent argmax would swap two events", () => {
    const logp = Float64Array.from([-5, -4, -3, -1, -9, -1, -9, -9]);
    const frames = decodeOrdered(logp, 2, 4);
    expect(frames[0]).toBeLessThan(frames[1]);
    // Best ordered pair is (0, 1): -5 + -1 = -6, beating e.g. (2, 3): -3 + -9 = -12.
    expect(frames).toEqual([0, 1]);
  });

  it("agrees with argmax when the argmax is already ordered", () => {
    const logp = Float64Array.from([-1, -5, -5, -5, -5, -1, -5, -5, -5, -5, -1, -5]);
    expect(decodeOrdered(logp, 3, 4)).toEqual(decodeArgmax(logp, 3, 4));
  });

  it("finds the optimal ordered assignment (checked by exhaustive search)", () => {
    const rand = seededRandom(7);
    for (let trial = 0; trial < 200; trial++) {
      const events = 1 + Math.floor(rand() * 4);
      const T = 4 + Math.floor(rand() * 9);
      const minGap = Math.floor(rand() * 2);
      if (T < 1 + (events - 1) * minGap) continue;
      const logp = Float64Array.from({ length: events * T }, () => -10 * rand());
      const frames = decodeOrdered(logp, events, T, minGap);
      for (let e = 1; e < events; e++) expect(frames[e] - frames[e - 1]).toBeGreaterThanOrEqual(minGap);
      const score = frames.reduce((s, t, e) => s + logp[e * T + t], 0);
      expect(score).toBeCloseTo(bruteForceOrdered(logp, events, T, minGap), 10);
    }
  });

  it("falls back to argmax when the clip is shorter than the event sequence", () => {
    const logp = Float64Array.from([-1, -2, -2, -1, -1, -2]);
    expect(decodeOrdered(logp, 3, 2)).toEqual(decodeArgmax(logp, 3, 2));
  });
});
