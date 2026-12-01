import { describe, expect, it } from "vitest";
import type { Landmark, PoseFrame, PoseTrack } from "../../types";
import { SWING_EVENTS } from "../../types";
import { decodeArgmax, decodeOrdered, logSoftmaxOverTime } from "./decode";
import { computeFeatures, NUM_FEATURES } from "./features";
import { eventProbabilities, predictEvents } from "./index";
import { forward, loadNet, type SerializedWeights } from "./net";
import parity from "./__fixtures__/parity.json";
import weights from "./weights.json";

/**
 * Train/serve parity: ml/export.py ran the Python feature code and a numpy forward pass of
 * the shipped (float16) weights on real GolfDB clips. The TypeScript path must agree.
 */

interface ParityCase {
  id: number;
  img: number[];
  world: number[];
  ok: boolean[];
  featureRows: number[];
  features: number[][];
  logits: number[][];
  argmax: number[];
  ordered: number[];
  labels: number[];
}

const cases = (parity as { cases: ParityCase[] }).cases;
const net = loadNet(weights as SerializedWeights);

function toTrack(c: ParityCase, width = 160, height = 160): PoseTrack {
  const frames: PoseFrame[] = c.ok.map((ok, t) => {
    const img: Landmark[] = [];
    const world: Landmark[] = [];
    for (let j = 0; j < 33; j++) {
      const i = (t * 33 + j) * 4;
      const w = (t * 33 + j) * 3;
      img.push({ x: c.img[i], y: c.img[i + 1], z: c.img[i + 2], v: c.img[i + 3] });
      world.push({ x: c.world[w], y: c.world[w + 1], z: c.world[w + 2], v: c.img[i + 3] });
    }
    return { t: (t * 1000) / 30, img, world, ok };
  });
  return { fps: 30, width, height, frames };
}

describe("parity with the Python training code", () => {
  it("covers a fully detected clip and one with dropped detections", () => {
    expect(cases.length).toBe(2);
    expect(cases[0].ok.every(Boolean)).toBe(true);
    expect(cases[1].ok.some((ok) => !ok)).toBe(true);
  });

  for (const c of cases) {
    it(`clip ${c.id}: features match ml/features.py`, () => {
      const f = computeFeatures(toTrack(c));
      let maxDiff = 0;
      c.featureRows.forEach((t, r) => {
        for (let k = 0; k < NUM_FEATURES; k++) {
          maxDiff = Math.max(maxDiff, Math.abs(f.data[t * NUM_FEATURES + k] - c.features[r][k]));
        }
      });
      expect(maxDiff).toBeLessThan(1e-3);
    });

    it(`clip ${c.id}: logits and decoded events match the Python forward pass`, () => {
      const f = computeFeatures(toTrack(c));
      const logits = forward(net, f.data, f.frames);
      const T = f.frames;
      let maxDiff = 0;
      for (let e = 0; e < 8; e++) {
        for (let t = 0; t < T; t++) maxDiff = Math.max(maxDiff, Math.abs(logits[e * T + t] - c.logits[e][t]));
      }
      expect(maxDiff).toBeLessThan(1e-3);
      const logp = logSoftmaxOverTime(logits, 8, T);
      expect(decodeArgmax(logp, 8, T)).toEqual(c.argmax);
      expect(decodeOrdered(logp, 8, T)).toEqual(c.ordered);
    });
  }
});

describe("predictEvents", () => {
  const track = toTrack(cases[0]);

  it("returns eight ordered frames inside the track with probabilities as confidence", () => {
    const { frames, confidence } = predictEvents(track);
    expect(frames).toHaveLength(SWING_EVENTS.length);
    for (let e = 1; e < frames.length; e++) expect(frames[e]).toBeGreaterThan(frames[e - 1]);
    expect(frames[0]).toBeGreaterThanOrEqual(0);
    expect(frames[7]).toBeLessThan(track.frames.length);
    for (const p of confidence) {
      expect(p).toBeGreaterThan(0);
      expect(p).toBeLessThanOrEqual(1);
    }
  });

  it("locates the events of a real clip within the GolfDB tolerance", () => {
    const { frames } = predictEvents(track);
    const labels = cases[0].labels;
    const tol = Math.max(Math.round((labels[5] - labels[0]) / 30), 1);
    const correct = frames.filter((f, e) => Math.abs(f - labels[e]) <= tol).length;
    // Training data for the shipped model, so this checks wiring, not accuracy.
    expect(correct).toBeGreaterThanOrEqual(6);
  });

  it("gives per-frame probabilities that sum to one for every event", () => {
    const probs = eventProbabilities(track);
    expect(probs).toHaveLength(8);
    for (const p of probs) {
      expect(p).toHaveLength(track.frames.length);
      expect(p.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 4);
    }
  });

  it("is unchanged when the same video arrives in a non-square frame", () => {
    // Same pixels, reported in a 320x160 frame: normalised x halves, the pixel geometry is equal.
    const wide = toTrack(cases[0], 320, 160);
    for (const f of wide.frames) for (const p of f.img) p.x = (p.x * 160) / 320;
    const a = computeFeatures(track).data;
    const b = computeFeatures(wide).data;
    let maxDiff = 0;
    for (let i = 0; i < a.length; i++) maxDiff = Math.max(maxDiff, Math.abs(a[i] - b[i]));
    expect(maxDiff).toBeLessThan(1e-5);
    expect(predictEvents(wide).frames).toEqual(predictEvents(track).frames);
  });

  it("uses the frame size: squashing x inside the same square frame does change the features", () => {
    const stretched = toTrack(cases[0]);
    for (const f of stretched.frames) for (const p of f.img) p.x *= 0.5;
    const a = computeFeatures(track).data;
    const b = computeFeatures(stretched).data;
    expect(a.some((v, i) => Math.abs(v - b[i]) > 1e-3)).toBe(true);
  });
});

describe("missing frames", () => {
  const full = toTrack(cases[0]);

  /** Copy of the track with frames [from, to) reported as "no person detected". */
  function dropFrames(from: number, to: number): PoseTrack {
    const zero = (): Landmark => ({ x: 0, y: 0, z: 0, v: 0 });
    return {
      ...full,
      frames: full.frames.map((f, t) =>
        t >= from && t < to ? { t: f.t, ok: false, img: f.img.map(zero), world: f.world.map(zero) } : f,
      ),
    };
  }

  it("fills a gap by linear interpolation between the detections around it", () => {
    const gap = dropFrames(40, 44);
    const f = computeFeatures(gap).data;
    const T = full.frames.length;
    expect(T).toBeGreaterThan(50);
    // Visibility of the nose (feature 109) at frame 42 lies 3/5 of the way from frame 39 to 44.
    const v39 = full.frames[39].img[0].v;
    const v44 = full.frames[44].img[0].v;
    expect(f[42 * NUM_FEATURES + 109]).toBeCloseTo((2 * v39 + 3 * v44) / 5, 5);
    // The "detected" flag records the gap.
    expect(f[42 * NUM_FEATURES + 124]).toBe(0);
    expect(f[39 * NUM_FEATURES + 124]).toBe(1);
  });

  it("holds the nearest detection at the start and end of the track", () => {
    const T = full.frames.length;
    const lead = computeFeatures(dropFrames(0, 5)).data;
    const tail = computeFeatures(dropFrames(T - 5, T)).data;
    for (const k of [0, 1, 64, 109]) {
      expect(lead[0 * NUM_FEATURES + k]).toBeCloseTo(lead[5 * NUM_FEATURES + k], 6);
      expect(tail[(T - 1) * NUM_FEATURES + k]).toBeCloseTo(tail[(T - 6) * NUM_FEATURES + k], 6);
    }
  });

  it("still predicts ordered events with a few frames missing", () => {
    const { frames } = predictEvents(dropFrames(30, 34));
    const ref = predictEvents(full).frames;
    for (let e = 1; e < 8; e++) expect(frames[e]).toBeGreaterThan(frames[e - 1]);
    const moved = frames.filter((f, e) => Math.abs(f - ref[e]) > 2).length;
    expect(moved).toBeLessThanOrEqual(1);
  });

  it("returns finite output when no frame has a person", () => {
    const empty = dropFrames(0, full.frames.length);
    const probs = eventProbabilities(empty);
    for (const p of probs) for (const x of p) expect(Number.isFinite(x)).toBe(true);
    expect(predictEvents(empty).frames).toHaveLength(8);
  });
});
