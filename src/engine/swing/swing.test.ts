import { describe, expect, it } from "vitest";
import { LM, type PoseFrame, type PoseTrack } from "../types";
import { heuristicDetail, heuristicEvents } from "./heuristic";
import { classifyView } from "./view";
import { findSwingWindows, SwingAutoCapture, type CapturedSwing } from "./window";
import { computeMetrics, computeTempo, formatMetricValue, type MetricId, type SwingMetric } from "./metrics";
import { analyzeSwing } from "./analyze";
import { smoothTrack } from "../filters/oneEuro";
import { BODY, neutralPose, scenePoints, synthSwing, synthTrack, type SynthSwingOptions } from "../testing/synth";

const VIEWS = ["face-on", "down-the-line"] as const;
const HANDS = ["right", "left"] as const;

/** The kinematic rules alone, without the GolfDB-calibrated address lead and finish lag. */
const KINEMATIC = { addressLead: 0, finishLag: 0 };

describe("heuristicEvents on a synthetic swing", () => {
  for (const view of VIEWS) {
    for (const handedness of HANDS) {
      it(`${view}, ${handedness}-handed, 1 px noise: top, impact and lead-arm crossings within 2 frames`, () => {
        const sw = synthSwing({ view, handedness, noise: { imagePx: 1, worldM: 0.005 }, seed: 4 });
        const got = heuristicEvents(smoothTrack(sw.track), KINEMATIC).frames;
        const truth = sw.events.frames;
        for (const e of [2, 3, 4, 5]) expect(Math.abs(got[e] - truth[e])).toBeLessThanOrEqual(2);
        // Hand-motion onset vs the last frame of a perfectly still body. Down the line the
        // takeaway first moves the hands toward the camera, which the image barely shows, so the
        // onset is seen later (4 frames here).
        expect(Math.abs(got[0] - truth[0])).toBeLessThanOrEqual(view === "face-on" ? 2 : 4);
        for (let i = 1; i < 8; i++) expect(got[i]).toBeGreaterThanOrEqual(got[i - 1]);
      });
    }
  }

  it("applies the calibrated address lead in proportion to the backswing", () => {
    const sw = synthSwing();
    const plain = heuristicDetail(sw.track, KINEMATIC);
    const led = heuristicDetail(sw.track);
    const { onset, top } = plain.span;
    expect(led.events.frames[0]).toBe(Math.round(onset - 0.62 * (top - onset)));
  });

  it("throws when the track has almost no pose", () => {
    const sw = synthSwing({ dropout: 0.97, seed: 2 });
    expect(() => heuristicEvents(sw.track)).toThrow(/frames with a pose/);
  });
});

describe("classifyView", () => {
  for (const view of VIEWS) {
    for (const handedness of HANDS) {
      it(`recognises ${view}, ${handedness}-handed`, () => {
        const sw = synthSwing({ view, handedness, noise: { imagePx: 1, worldM: 0.005 }, seed: 8 });
        const est = classifyView(sw.track, sw.events.frames[0], sw.events.frames[3]);
        expect(est.view).toBe(view);
        expect(est.handedness).toBe(handedness);
      });
    }
  }
});

/** A long session: idle, swing, idle with a slow overhead stretch, swing, idle. */
function session(): { track: PoseTrack; impacts: number[] } {
  const fps = 30;
  const a = synthSwing({ seed: 1 });
  const b = synthSwing({ seed: 2, backswingS: 1.0, downswingS: 0.3 });
  const stretch = (tS: number) => {
    const p = neutralPose();
    const u = Math.min(1, Math.max(0, (tS - 1) / 2)) * Math.min(1, Math.max(0, (5 - tS) / 2));
    p.arms.left = { elevation: 170 * u, plane: 0, elbowFlexion: 0 };
    p.arms.right = { elevation: 170 * u, plane: 0, elbowFlexion: 0 };
    return p;
  };
  const stretchTrack = synthTrack(stretch, { fps, durationS: 6 });
  // Stand still after the last swing so a live capture has time to see it finish.
  const idle = synthTrack(() => b.poseAt(1e9), { fps, durationS: 2 });
  const parts = [a.track, stretchTrack, b.track, idle];
  const frames: PoseFrame[] = [];
  const impacts: number[] = [];
  let offset = 0;
  for (const [k, part] of parts.entries()) {
    if (k === 0) impacts.push(offset + a.events.frames[5]);
    if (k === 2) impacts.push(offset + b.events.frames[5]);
    for (const f of part.frames) frames.push({ ...f, t: ((frames.length) * 1000) / fps });
    offset += part.frames.length;
  }
  return { track: { ...a.track, frames }, impacts };
}

describe("findSwingWindows", () => {
  it("finds both swings in a long session and ignores a slow overhead stretch", () => {
    const { track, impacts } = session();
    const windows = findSwingWindows(smoothTrack(track));
    expect(windows).toHaveLength(2);
    windows.forEach((w, i) => {
      expect(Math.abs(w.impact - impacts[i])).toBeLessThanOrEqual(2);
      expect(w.start).toBeLessThan(w.address);
      expect(w.end).toBeGreaterThan(w.finish);
    });
    expect(windows[0].end).toBeLessThan(windows[1].start);
  });

  it("returns nothing for a still person", () => {
    expect(findSwingWindows(synthTrack(() => neutralPose(), { fps: 30, durationS: 5 }))).toEqual([]);
  });
});

describe("SwingAutoCapture", () => {
  it("emits each swing of a live stream exactly once, after it has finished", () => {
    const { track, impacts } = session();
    const capture = new SwingAutoCapture(track.width, track.height);
    const got: { at: number; swing: CapturedSwing }[] = [];
    track.frames.forEach((f, i) => {
      const s = capture.push(f);
      if (s) got.push({ at: i, swing: s });
    });
    expect(got).toHaveLength(2);
    got.forEach(({ at, swing }, i) => {
      expect(at).toBeGreaterThan(impacts[i]);
      const impactT = track.frames[impacts[i]].t;
      expect(Math.abs(swing.track.frames[swing.window.impact].t - impactT)).toBeLessThanOrEqual(70);
    });
  });
});

function byId(metrics: SwingMetric[]): Partial<Record<MetricId, SwingMetric>> {
  return Object.fromEntries(metrics.map((m) => [m.id, m]));
}

/** Head centre (mean of nose, eyes, ears) in noiseless scene coordinates at a frame index. */
function headAt(sw: ReturnType<typeof synthSwing>, frame: number) {
  const s = scenePoints(sw.poseAt(frame / sw.options.fps));
  const idx: number[] = [LM.NOSE, LM.LEFT_EYE, LM.RIGHT_EYE, LM.LEFT_EAR, LM.RIGHT_EAR];
  return {
    x: idx.reduce((a, i) => a + s[i].x, 0) / idx.length,
    y: idx.reduce((a, i) => a + s[i].y, 0) / idx.length,
  };
}

describe("computeMetrics on a synthetic swing with known answers", () => {
  const opts: Partial<SynthSwingOptions> = { shoulderTurn: 85, hipTurn: 45, leadElbowTop: 10 };

  it("face-on: turns, arm bend, sway, lift, stance width, tempo", () => {
    const sw = synthSwing({ ...opts, view: "face-on" });
    const [address, , , top, , impact] = sw.events.frames;
    const m = byId(computeMetrics(sw.track, sw.events, "face-on", "right"));
    // Turning 85° about a spine bent 40° forward turns the shoulder line atan(tan 85° · cos 40°) about vertical.
    const rad = Math.PI / 180;
    const shoulderTruth = Math.atan2(Math.sin(85 * rad) * Math.cos(40 * rad), Math.cos(85 * rad)) / rad;
    expect(m.shoulder_turn_top?.value).toBeCloseTo(shoulderTruth, 6);
    expect(m.hip_turn_top?.value).toBeCloseTo(45, 6);
    expect(m.x_factor_top?.value).toBeCloseTo(shoulderTruth - 45, 6);
    expect(m.lead_arm_bend_top?.value).toBeCloseTo(10, 6);
    const sw100 = BODY.shoulderWidth / 100;
    expect(m.hip_sway_top?.value).toBeCloseTo(-0.03 / sw100, 6);
    expect(m.hip_sway_impact?.value).toBeCloseTo(0.05 / sw100, 6);
    expect(m.head_sway_top?.value).toBeCloseTo(-0.02 / sw100, 6);
    expect(m.head_sway_impact?.value).toBeCloseTo(-0.03 / sw100, 6);
    const lift = (headAt(sw, address).y - headAt(sw, top).y) / sw100;
    expect(m.head_lift_top?.value).toBeCloseTo(lift, 6);
    const s0 = scenePoints(sw.poseAt(address / sw.options.fps));
    expect(m.stance_width?.value).toBeCloseTo(Math.abs(s0[LM.LEFT_ANKLE].x - s0[LM.RIGHT_ANKLE].x) / BODY.shoulderWidth, 6);
    expect(m.backswing_time?.value).toBeCloseTo((top - address) / 30, 9);
    expect(m.downswing_time?.value).toBeCloseTo((impact - top) / 30, 9);
    expect(m.tempo_ratio?.value).toBeCloseTo(3, 9);
    // Down-the-line-only metrics are not reported face-on.
    expect(m.forward_bend_change).toBeUndefined();
    expect(m.knee_flex_address).toBeUndefined();
  });

  it("down-the-line: posture change and knee flex, no sideways sway", () => {
    const sw = synthSwing({ ...opts, view: "down-the-line", addressBend: 40, impactBend: 36, kneeFlexAddress: 20 });
    const m = byId(computeMetrics(sw.track, sw.events, "down-the-line", "right"));
    expect(m.forward_bend_change?.value).toBeCloseTo(-4, 6);
    // The leg also flexes 8° at the hip and is abducted 7° (toward the camera), so the image
    // angle is a projection of the 20° knee flexion, not an exact copy.
    expect(Math.abs((m.knee_flex_address?.value ?? 0) - 20)).toBeLessThan(2);
    expect(m.head_sway_top).toBeUndefined();
    expect(m.stance_width).toBeUndefined();
  });

  it("stays close under landmark noise after smoothing", () => {
    const sw = synthSwing({ ...opts, view: "face-on", noise: { imagePx: 2, worldM: 0.01 }, seed: 12 });
    const m = byId(computeMetrics(smoothTrack(sw.track), sw.events, "face-on", "right"));
    // 1 cm of world noise on hips 26 cm apart is worth ~3° of hip-line direction per frame.
    expect(Math.abs((m.hip_turn_top?.value ?? 0) - 45)).toBeLessThan(5);
    expect(Math.abs((m.lead_arm_bend_top?.value ?? 0) - 10)).toBeLessThan(4);
    expect(Math.abs((m.hip_sway_impact?.value ?? 0) - 0.05 / (BODY.shoulderWidth / 100))).toBeLessThan(3);
  });

  it("skips handedness-dependent metrics when handedness is unknown, and every metric is complete", () => {
    const sw = synthSwing();
    const metrics = computeMetrics(sw.track, sw.events, "unknown", "unknown");
    const ids = metrics.map((x) => x.id);
    expect(ids).not.toContain("lead_arm_bend_top");
    expect(ids).toContain("shoulder_turn_top");
    for (const x of metrics) {
      expect(x.how.length).toBeGreaterThan(10);
      expect(x.confidence).toBeGreaterThan(0.9);
      expect(Number.isFinite(x.value)).toBe(true);
      expect(x.reference).toBeNull(); // no reference for an unknown view
      expect(formatMetricValue(x)).not.toContain("NaN");
    }
  });
});

describe("computeTempo", () => {
  it("flags a downswing too slow to be real time", () => {
    const fast = synthSwing();
    expect(computeTempo(fast.track, fast.events).possiblySlowMotion).toBe(false);
    const slow = synthSwing({ backswingS: 2.4, downswingS: 0.8 });
    const t = computeTempo(slow.track, slow.events);
    expect(t.possiblySlowMotion).toBe(true);
    expect(t.ratio).toBeCloseTo(3, 1);
  });
});

describe("analyzeSwing", () => {
  it("returns events, view, metrics and chart series for a synthetic swing", () => {
    const sw = synthSwing({ noise: { imagePx: 1, worldM: 0.005 }, seed: 6 });
    const a = analyzeSwing(sw.track, { events: "heuristic" });
    expect(a.eventSource).toBe("heuristic");
    expect(a.modelError).toBeNull();
    expect(a.view.view).toBe("face-on");
    expect(a.view.handedness).toBe("right");
    expect(a.events.frames).toHaveLength(8);
    expect(a.metrics.length).toBeGreaterThan(10);
    const n = sw.track.frames.length;
    for (const s of [a.series.handHeight, a.series.handSpeed, a.series.shoulderTurn, a.series.hipTurn]) expect(s).toHaveLength(n);
    // Turning back reads positive at the top for the chart.
    expect(a.series.shoulderTurn[a.events.frames[3]] ?? 0).toBeGreaterThan(60);
    expect(a.quality.detectedFraction).toBe(1);
  });

  it("uses the learned model in auto mode or records why it fell back", () => {
    const sw = synthSwing({ seed: 6 });
    const a = analyzeSwing(sw.track);
    if (a.eventSource === "model") expect(a.modelError).toBeNull();
    else expect(typeof a.modelError).toBe("string");
    for (let i = 1; i < 8; i++) expect(a.events.frames[i]).toBeGreaterThanOrEqual(a.events.frames[i - 1]);
  });

  it("honours view and handedness overrides", () => {
    const sw = synthSwing({ view: "down-the-line" });
    const a = analyzeSwing(sw.track, { events: "heuristic", view: "face-on", handedness: "left" });
    expect(a.view.view).toBe("face-on");
    expect(a.view.handedness).toBe("left");
    expect(a.metrics.some((m) => m.id === "head_sway_top")).toBe(true);
  });
});
