import { describe, expect, it } from "vitest";
import { LM, type PoseFrame } from "./types";
import { assessFrame, assessTrack, FULL_BODY } from "./quality";
import { neutralPose, renderPose, synthTrack } from "./testing/synth";

const W = 1280;
const H = 720;

describe("assessFrame", () => {
  it("passes a whole body in frame", () => {
    const q = assessFrame(renderPose(neutralPose(), 0));
    expect(q.ok).toBe(true);
    expect(q.score).toBe(1);
    expect(q.hint).toBeNull();
  });

  it("asks the person to step back when the feet are cut off", () => {
    // Zoom in so the feet fall below the frame.
    const f = renderPose(neutralPose(), 0, { width: W, height: H, projection: "orthographic", distance: 4, heightPerMetre: 0.6 });
    const q = assessFrame(f);
    expect(q.ok).toBe(false);
    expect(q.edges).toContain("bottom");
    expect(q.outOfFrame).toEqual(expect.arrayContaining([LM.LEFT_ANKLE, LM.RIGHT_ANKLE]));
    expect(q.hint).toBe("Step back: your feet are out of frame.");
  });

  it("asks the person to move to the middle when they leave by one side", () => {
    const f = renderPose(neutralPose(), 0);
    const shifted: PoseFrame = { ...f, img: f.img.map((l) => ({ ...l, x: l.x + 0.47 })) };
    const q = assessFrame(shifted);
    expect(q.edges).toEqual(["right"]);
    expect(q.hint?.startsWith("Move toward the middle of the frame")).toBe(true);
  });

  it("names poorly visible body parts", () => {
    const f = renderPose(neutralPose(), 0, undefined, undefined, undefined, (i) =>
      i === LM.LEFT_KNEE || i === LM.RIGHT_KNEE ? 0.2 : 0.9,
    );
    const q = assessFrame(f, FULL_BODY);
    expect(q.lowVisibility).toEqual([LM.LEFT_KNEE, LM.RIGHT_KNEE]);
    expect(q.score).toBeCloseTo(1 - 2 / FULL_BODY.length, 9);
    expect(q.hint).toMatch(/^Your knees are hard to see/);
  });

  it("reports a missing person", () => {
    const f = renderPose(neutralPose(), 0);
    expect(assessFrame({ ...f, ok: false }).hint).toBe("No one detected: step into view of the camera.");
  });
});

describe("assessTrack", () => {
  it("summarises detection and the most common problem", () => {
    const track = synthTrack(() => neutralPose(), { fps: 30, durationS: 2, dropout: 0.25, seed: 11 });
    const q = assessTrack(track);
    const missing = track.frames.filter((f) => !f.ok).length / track.frames.length;
    expect(q.detectedFraction).toBeCloseTo(1 - missing, 9);
    expect(q.goodFraction).toBeCloseTo(1 - missing, 9);
    expect(q.commonHint).toBe("No one detected: step into view of the camera.");
  });
});
