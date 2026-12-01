import { describe, expect, it } from "vitest";
import { phaseAt, phaseSpans } from "./swingDisplay";

const events = { frames: [10, 20, 30, 40, 44, 48, 60, 80], confidence: Array(8).fill(1) };

describe("phaseAt", () => {
  it("names event frames and the phases between them", () => {
    expect(phaseAt(5, events)).toBe("Before address");
    expect(phaseAt(10, events)).toBe("Address");
    expect(phaseAt(25, events)).toBe("Backswing");
    expect(phaseAt(40, events)).toBe("Top");
    expect(phaseAt(46, events)).toBe("Downswing");
    expect(phaseAt(70, events)).toBe("Follow-through");
    expect(phaseAt(90, events)).toBe("After finish");
  });
});

describe("phaseSpans", () => {
  it("splits address-finish at top and impact", () => {
    expect(phaseSpans(events).map((p) => [p.from, p.to])).toEqual([[10, 40], [40, 48], [48, 80]]);
  });
});
