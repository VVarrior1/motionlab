/**
 * A range-of-motion set: push camera frames, get live angles and completed reps, and a summary
 * (best and mean range, left/right symmetry, consistency, tempo, compensation flags).
 */
import type { PoseFrame } from "../types";
import { PoseSmoother, type PoseSmootherOptions } from "../filters/oneEuro";
import { assessFrame, type FrameQuality } from "../quality";
import { SIDES, type Movement, type MovementId, type NormativeRange, type Side } from "./movements";
import { measureAngle, trunkLean } from "./measure";
import { RepCounter, type Rep, type RepPhase } from "./repCounter";

export interface CompensationFlag {
  kind: "trunk-lean";
  /** Change in trunk lean from rep start to peak (deg, absolute). */
  value: number;
  threshold: number;
  message: string;
}

export interface SessionRep extends Rep {
  flags: CompensationFlag[];
}

export interface RangeUpdate {
  t: number;
  /** Filtered clinical angle per side (deg), null when that side is not visible. */
  angles: Record<Side, number | null>;
  phase: Record<Side, RepPhase>;
  /** Reps completed by this frame. */
  newReps: SessionRep[];
  quality: FrameQuality;
}

export interface SideSummary {
  count: number;
  /** Highest peak angle of any rep (deg). */
  bestPeak: number;
  meanPeak: number;
  /** Mean excursion, peak - trough (deg). */
  meanRom: number;
  /** Standard deviation of the peaks (deg): lower = more consistent. */
  peakSd: number;
  meanUpMs: number;
  meanDownMs: number;
  meanDurationMs: number;
  flaggedReps: number;
}

export interface RangeSummary {
  movement: MovementId;
  perSide: Record<Side, SideSummary | null>;
  /** 100 · smaller / larger mean peak of the two sides; null unless both sides have reps. */
  symmetryPct: number | null;
  normal: NormativeRange;
}

/** How long a trunk-lean sample is kept for looking up rep start and peak (ms). */
const LEAN_HISTORY_MS = 20000;

function mean(v: number[]): number {
  return v.reduce((a, b) => a + b, 0) / v.length;
}

function sd(v: number[]): number {
  if (v.length < 2) return 0;
  const m = mean(v);
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1));
}

function summarise(reps: SessionRep[]): SideSummary | null {
  if (reps.length === 0) return null;
  const peaks = reps.map((r) => r.peak);
  return {
    count: reps.length,
    bestPeak: Math.max(...peaks),
    meanPeak: mean(peaks),
    meanRom: mean(reps.map((r) => r.rom)),
    peakSd: sd(peaks),
    meanUpMs: mean(reps.map((r) => r.upMs)),
    meanDownMs: mean(reps.map((r) => r.downMs)),
    meanDurationMs: mean(reps.map((r) => r.durationMs)),
    flaggedReps: reps.filter((r) => r.flags.length > 0).length,
  };
}

export class RangeSession {
  private readonly smoother: PoseSmoother;
  private readonly counters: Record<Side, RepCounter>;
  private readonly leanHistory: { t: number; lean: number }[] = [];
  private readonly done: SessionRep[] = [];

  constructor(
    readonly movement: Movement,
    private readonly width: number,
    private readonly height: number,
    smoothing: Partial<PoseSmootherOptions> = {},
  ) {
    this.smoother = new PoseSmoother(smoothing, width / height);
    this.counters = {
      left: new RepCounter(movement.rep, "left"),
      right: new RepCounter(movement.rep, "right"),
    };
  }

  get reps(): readonly SessionRep[] {
    return this.done;
  }

  push(raw: PoseFrame): RangeUpdate {
    const frame = this.smoother.push(raw);
    const lean = trunkLean(frame, this.width, this.height);
    if (lean !== null) this.leanHistory.push({ t: frame.t, lean });
    while (this.leanHistory.length && this.leanHistory[0].t < frame.t - LEAN_HISTORY_MS) this.leanHistory.shift();

    const required = SIDES.flatMap((s) => this.movement.angle.points[s]);
    const newReps: SessionRep[] = [];
    const angles = { left: null, right: null } as Record<Side, number | null>;
    const phase = { left: "rest", right: "rest" } as Record<Side, RepPhase>;
    for (const side of SIDES) {
      const measured = measureAngle(frame, this.movement.angle, side, this.width, this.height);
      const counter = this.counters[side];
      const rep = counter.push(frame.t, measured);
      angles[side] = measured === null ? null : counter.angle;
      phase[side] = counter.phase;
      if (rep) {
        const withFlags: SessionRep = { ...rep, flags: this.flagsFor(rep) };
        this.done.push(withFlags);
        newReps.push(withFlags);
      }
    }
    return {
      t: frame.t,
      angles,
      phase,
      newReps,
      quality: assessFrame(frame, [...new Set(required)]),
    };
  }

  summary(): RangeSummary {
    const perSide = {
      left: summarise(this.done.filter((r) => r.side === "left")),
      right: summarise(this.done.filter((r) => r.side === "right")),
    };
    const l = perSide.left?.meanPeak;
    const r = perSide.right?.meanPeak;
    const symmetryPct = l !== undefined && r !== undefined && Math.max(l, r) > 0
      ? (100 * Math.min(l, r)) / Math.max(l, r)
      : null;
    return { movement: this.movement.id, perSide, symmetryPct, normal: this.movement.normal };
  }

  private leanAt(t: number): number | null {
    let best: { t: number; lean: number } | null = null;
    for (const s of this.leanHistory) {
      if (!best || Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
    }
    return best ? best.lean : null;
  }

  private flagsFor(rep: Rep): CompensationFlag[] {
    const check = this.movement.compensation;
    if (!check) return [];
    const start = this.leanAt(rep.startT);
    const peak = this.leanAt(rep.peakT);
    if (start === null || peak === null) return [];
    const change = Math.abs(peak - start);
    if (change <= check.maxDeg) return [];
    return [{
      kind: check.kind,
      value: change,
      threshold: check.maxDeg,
      message: `Trunk leaned ${Math.round(change)}° during this rep. ${check.explanation}`,
    }];
  }
}
