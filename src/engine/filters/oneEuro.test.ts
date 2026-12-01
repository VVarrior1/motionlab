import { describe, expect, it } from "vitest";
import { LM, type PoseFrame } from "../types";
import { OneEuroFilter, PoseSmoother, smoothTrack } from "./oneEuro";
import { gaussian, mulberry32, neutralPose, synthSwing, synthTrack } from "../testing/synth";

function std(v: number[]): number {
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length);
}

describe("OneEuroFilter", () => {
  it("passes a constant through unchanged", () => {
    const f = new OneEuroFilter({ minCutoff: 1, beta: 0, dCutoff: 1 });
    for (let i = 0; i < 30; i++) expect(f.filter(3.5, i / 30)).toBe(3.5);
  });

  it("attenuates white noise on a still signal as a first-order low-pass should", () => {
    const rng = mulberry32(7);
    const f = new OneEuroFilter({ minCutoff: 1, beta: 0, dCutoff: 1 });
    const raw: number[] = [];
    const out: number[] = [];
    for (let i = 0; i < 3000; i++) {
      const v = gaussian(rng);
      raw.push(v);
      out.push(f.filter(v, i / 30));
    }
    // With beta = 0 it is an exponential smoother with alpha = 1 / (1 + tau / dt), which passes
    // sqrt(alpha / (2 - alpha)) of white noise's standard deviation (0.32 at 1 Hz, 30 fps).
    const alpha = 1 / (1 + 1 / (2 * Math.PI) / (1 / 30));
    const expected = Math.sqrt(alpha / (2 - alpha));
    expect(std(out.slice(30)) / std(raw)).toBeCloseTo(expected, 1);
  });

  it("follows fast motion with less lag when beta is higher", () => {
    const lagAt = (beta: number) => {
      const f = new OneEuroFilter({ minCutoff: 1, beta, dCutoff: 1 });
      let worst = 0;
      for (let i = 0; i < 60; i++) {
        const v = 10 * i / 30; // ramp at 10 units/s
        worst = Math.max(worst, v - f.filter(v, i / 30));
      }
      return worst;
    };
    expect(lagAt(1)).toBeLessThan(lagAt(0) / 3);
  });

  it("ignores a repeated timestamp", () => {
    const f = new OneEuroFilter({ minCutoff: 1, beta: 0, dCutoff: 1 });
    f.filter(0, 0);
    const a = f.filter(1, 0.1);
    expect(f.filter(100, 0.1)).toBe(a);
  });
});

describe("PoseSmoother", () => {
  const W = 1280;
  const H = 720;

  /** RMS wrist error of a smoothed noisy still pose, relative to the raw noisy one. */
  function jitterRatio(mode: "causal" | "zero-phase"): number {
    const track = synthTrack(() => neutralPose(), { fps: 30, durationS: 4, noise: { imagePx: 3, worldM: 0.01 }, seed: 3 });
    const clean = synthTrack(() => neutralPose(), { fps: 30, durationS: 4 });
    const err = (t: typeof track) =>
      t.frames.slice(15).map((f, i) => (f.img[LM.LEFT_WRIST].x - clean.frames[i + 15].img[LM.LEFT_WRIST].x) * W);
    const rms = (v: number[]) => Math.sqrt(v.reduce((a, b) => a + b * b, 0) / v.length);
    return rms(err(smoothTrack(track, {}, mode))) / rms(err(track));
  }

  /** Worst wrist position error through the downswing, in units of one frame's mean hand travel. */
  function downswingLag(mode: "causal" | "zero-phase"): number {
    const { track, events } = synthSwing();
    const smoothed = smoothTrack(track, {}, mode);
    const [, , , top, , impact] = events.frames;
    let worst = 0;
    let path = 0;
    for (let i = top; i <= impact; i++) {
      const a = track.frames[i].img[LM.LEFT_WRIST];
      const b = smoothed.frames[i].img[LM.LEFT_WRIST];
      worst = Math.max(worst, Math.hypot((a.x - b.x) * W, (a.y - b.y) * H));
      if (i > top) {
        const p = track.frames[i - 1].img[LM.LEFT_WRIST];
        path += Math.hypot((a.x - p.x) * W, (a.y - p.y) * H);
      }
    }
    return worst / (path / (impact - top));
  }

  it("cuts still-pose jitter (measured 0.58 causal, 0.51 zero-phase of raw)", () => {
    expect(jitterRatio("causal")).toBeLessThan(0.6);
    expect(jitterRatio("zero-phase")).toBeLessThan(0.55);
  });

  it("stays within a fraction of a frame of a fast downswing (measured 0.45 causal, 0.22 zero-phase)", () => {
    expect(downswingLag("causal")).toBeLessThan(0.5);
    expect(downswingLag("zero-phase")).toBeLessThan(0.3);
  });

  it("holds the last pose through a short gap and resets after a long one", () => {
    const s = new PoseSmoother({}, W / H);
    const base = synthTrack(() => neutralPose(), { fps: 30, durationS: 0.2 }).frames[0];
    const at = (t: number, ok = true): PoseFrame =>
      ok ? { ...base, t } : { t, ok: false, img: base.img.map(() => ({ x: 0, y: 0, z: 0, v: 0 })), world: base.world.map(() => ({ x: 0, y: 0, z: 0, v: 0 })) };
    s.push(at(0));
    s.push(at(33));
    const held = s.push(at(100, false));
    expect(held.ok).toBe(true);
    expect(held.img[LM.NOSE].x).toBeCloseTo(base.img[LM.NOSE].x, 9);
    expect(held.img[LM.NOSE].v).toBeCloseTo(base.img[LM.NOSE].v * 0.5, 9);
    const gone = s.push(at(600, false));
    expect(gone.ok).toBe(false);
    // After a long gap the next pose is taken as-is, not glided toward from stale state.
    const moved = { ...base, t: 1200, img: base.img.map((l) => ({ ...l, x: l.x + 0.2 })) };
    expect(s.push(moved).img[LM.NOSE].x).toBeCloseTo(base.img[LM.NOSE].x + 0.2, 9);
  });
});
