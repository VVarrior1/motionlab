import { describe, expect, it } from "vitest";
import { MOVEMENTS, type MovementId, type Side } from "./movements";
import { measureAngle } from "./measure";
import { RepCounter, type Rep } from "./repCounter";
import { RangeSession } from "./session";
import { gaussian, mulberry32, neutralPose, renderPose, type BodyPose, type NoiseOptions } from "../testing/synth";

const W = 1280;
const H = 720;
/** The hip sits 6 cm inside the shoulder over a 52 cm torso, so a hanging arm reads atan(6/52). */
const SHOULDER_REST_OFFSET = Math.atan2(0.19 - 0.13, 0.52) * (180 / Math.PI);

/** Pose a movement at a known clinical angle on both sides, and return that ground-truth angle. */
function posed(id: MovementId, angle: number): { pose: BodyPose; truth: number } {
  const p = neutralPose();
  switch (id) {
    case "shoulder-abduction":
      for (const s of ["left", "right"] as const) p.arms[s] = { elevation: angle, plane: 0, elbowFlexion: 0 };
      return { pose: p, truth: angle + SHOULDER_REST_OFFSET };
    case "shoulder-flexion":
      p.facing = 90;
      for (const s of ["left", "right"] as const) p.arms[s] = { elevation: angle, plane: 90, elbowFlexion: 0 };
      return { pose: p, truth: angle };
    case "elbow-flexion":
      for (const s of ["left", "right"] as const) p.arms[s] = { elevation: 5, plane: 0, elbowFlexion: angle };
      return { pose: p, truth: angle };
    case "squat":
      p.facing = 90;
      p.trunkBend = angle / 3;
      for (const s of ["left", "right"] as const) p.legs[s] = { hipFlexion: angle / 2, hipAbduction: 0, kneeFlexion: angle };
      return { pose: p, truth: angle };
    case "hip-abduction":
      p.legs.left.hipAbduction = angle;
      return { pose: p, truth: angle };
  }
}

const SIDE_FOR: Record<MovementId, Side> = {
  "shoulder-abduction": "left",
  "shoulder-flexion": "right",
  "elbow-flexion": "left",
  squat: "right",
  "hip-abduction": "left",
};

describe("measureAngle recovers the posed joint angle", () => {
  const ids = Object.keys(MOVEMENTS) as MovementId[];
  const sweep: Record<MovementId, number[]> = {
    "shoulder-abduction": [10, 45, 90, 135, 165],
    "shoulder-flexion": [10, 45, 90, 135, 170],
    "elbow-flexion": [5, 45, 90, 130],
    squat: [5, 30, 60, 100],
    "hip-abduction": [0, 10, 25, 40],
  };

  it.each(ids)("%s, clean landmarks: within 0.01°", (id) => {
    for (const a of sweep[id]) {
      const { pose, truth } = posed(id, a);
      const got = measureAngle(renderPose(pose, 0), MOVEMENTS[id].angle, SIDE_FOR[id], W, H);
      expect(got).not.toBeNull();
      expect(Math.abs((got as number) - truth)).toBeLessThan(0.01);
    }
  });

  // Single unsmoothed frames, 2 px image noise and 1 cm world noise per landmark. Measured mean
  // errors: shoulder abduction 1.65°, flexion 1.90°, elbow (3D) 3.15°, squat 1.61°, hip abduction
  // 2.11° (its pelvis segment is short, so the same pixel noise moves the angle more).
  const NOISY_BOUND: Record<MovementId, number> = {
    "shoulder-abduction": 2,
    "shoulder-flexion": 2.5,
    "elbow-flexion": 3.5,
    squat: 2,
    "hip-abduction": 2.5,
  };

  it.each(ids)("%s, noisy landmarks: mean error within the measured bound", (id) => {
    const rng = mulberry32(5);
    const noise: NoiseOptions = { imagePx: 2, worldM: 0.01 };
    const errors: number[] = [];
    for (let k = 0; k < 50; k++) {
      for (const a of sweep[id]) {
        const { pose, truth } = posed(id, a);
        const got = measureAngle(renderPose(pose, 0, undefined, noise, rng), MOVEMENTS[id].angle, SIDE_FOR[id], W, H);
        errors.push(Math.abs((got as number) - truth));
      }
    }
    expect(errors.reduce((s, e) => s + e, 0) / errors.length).toBeLessThan(NOISY_BOUND[id]);
  });

  it("skips a side whose landmarks are poorly visible", () => {
    const { pose } = posed("squat", 40);
    const f = renderPose(pose, 0, undefined, undefined, undefined, () => 0.3);
    expect(measureAngle(f, MOVEMENTS.squat.angle, "left", W, H)).toBeNull();
  });
});

/** Angle trace of `reps` repetitions from `rest` to `peak`, each `periodS` long, sampled at `fps`. */
function repTrace(reps: number, rest: number, peak: number, periodS: number, fps: number, noiseDeg: number, seed: number) {
  const rng = mulberry32(seed);
  const n = Math.round((reps * periodS + 2) * fps);
  return Array.from({ length: n }, (_, i) => {
    const tS = i / fps;
    const phase = tS < 1 || tS > 1 + reps * periodS ? 0 : (1 - Math.cos((2 * Math.PI * (tS - 1)) / periodS)) / 2;
    return { t: tS * 1000, angle: rest + (peak - rest) * phase + gaussian(rng) * noiseDeg };
  });
}

describe("RepCounter", () => {
  const th = MOVEMENTS["shoulder-abduction"].rep;

  it("counts exactly under 3° noise on 20 random seeds", () => {
    for (let seed = 1; seed <= 20; seed++) {
      const c = new RepCounter(th, "left");
      const reps: Rep[] = [];
      for (const s of repTrace(6, 10, 150, 2.5, 30, 3, seed)) {
        const r = c.push(s.t, s.angle);
        if (r) reps.push(r);
      }
      expect(reps.length).toBe(6);
    }
  });

  it("reports peak, trough, ROM and phase times of each rep", () => {
    const c = new RepCounter(th, "right");
    const reps: Rep[] = [];
    for (const s of repTrace(3, 10, 150, 3, 30, 0, 1)) {
      const r = c.push(s.t, s.angle);
      if (r) reps.push(r);
    }
    expect(reps.map((r) => r.index)).toEqual([1, 2, 3]);
    for (const r of reps) {
      // The One-Euro filter trims a little off a sharp peak.
      expect(r.peak).toBeGreaterThan(145);
      expect(r.peak).toBeLessThanOrEqual(150);
      expect(Math.abs(r.trough - 10)).toBeLessThan(1);
      expect(r.rom).toBeCloseTo(r.peak - r.trough, 9);
      expect(r.upMs + r.downMs).toBe(r.durationMs);
      // Symmetric cosine reps: up and down phases take about as long.
      expect(Math.abs(r.upMs - r.downMs)).toBeLessThan(250);
    }
  });

  it("ignores movements that never reach the minimum peak", () => {
    const c = new RepCounter(th, "left");
    for (const s of repTrace(4, 10, 50, 2, 30, 1, 3)) expect(c.push(s.t, s.angle)).toBeNull();
    expect(c.reps).toBe(0);
  });

  it("does not start a rep on slow drift above the threshold", () => {
    const c = new RepCounter(th, "left");
    // 10° -> 70° over 20 s (3°/s, below minVelocity) and back.
    for (let i = 0; i <= 1200; i++) {
      const tS = i / 30;
      const a = tS < 20 ? 10 + 3 * tS : 70 - 3 * (tS - 20);
      expect(c.push(tS * 1000, a)).toBeNull();
    }
  });

  it("abandons a rep interrupted by a long detection gap", () => {
    const c = new RepCounter(th, "left");
    const trace = repTrace(2, 10, 150, 2.5, 30, 0, 1);
    let count = 0;
    for (const s of trace) {
      // Lose the joint for 1 s around the first peak.
      const lost = s.t > 1800 && s.t < 2800;
      if (c.push(s.t, lost ? null : s.angle)) count++;
    }
    expect(count).toBe(1);
  });
});

describe("RangeSession", () => {
  function runSession(leftPeak: number, rightPeak: number, sideBend: number) {
    const session = new RangeSession(MOVEMENTS["shoulder-abduction"], W, H);
    const rng = mulberry32(9);
    const fps = 30;
    const periodS = 3;
    const reps = 4;
    for (let i = 0; i < (reps * periodS + 2) * fps; i++) {
      const tS = i / fps;
      const u = tS < 1 || tS > 1 + reps * periodS ? 0 : (1 - Math.cos((2 * Math.PI * (tS - 1)) / periodS)) / 2;
      const p = neutralPose();
      p.arms.left = { elevation: 5 + (leftPeak - 5) * u, plane: 0, elbowFlexion: 0 };
      p.arms.right = { elevation: 5 + (rightPeak - 5) * u, plane: 0, elbowFlexion: 0 };
      p.trunkSideBend = sideBend * u;
      session.push(renderPose(p, tS * 1000, undefined, { imagePx: 2, worldM: 0.01 }, rng));
    }
    return session;
  }

  it("counts both sides, reports best/mean range and symmetry", () => {
    const s = runSession(150, 110, 0).summary();
    expect(s.perSide.left?.count).toBe(4);
    expect(s.perSide.right?.count).toBe(4);
    const left = s.perSide.left?.meanPeak ?? 0;
    const right = s.perSide.right?.meanPeak ?? 0;
    expect(Math.abs(left - (150 + SHOULDER_REST_OFFSET))).toBeLessThan(5);
    expect(Math.abs(right - (110 + SHOULDER_REST_OFFSET))).toBeLessThan(5);
    expect(s.symmetryPct).toBeCloseTo((100 * right) / left, 9);
    expect(s.perSide.left?.peakSd).toBeLessThan(3);
    expect(s.perSide.left?.flaggedReps).toBe(0);
    expect(s.normal.max).toBe(180);
  });

  it("flags reps where the trunk leans sideways", () => {
    const session = runSession(150, 150, 20);
    expect(session.reps.length).toBe(8);
    for (const r of session.reps) {
      expect(r.flags).toHaveLength(1);
      expect(r.flags[0].value).toBeGreaterThan(10);
    }
  });
});
