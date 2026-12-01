/**
 * Streaming repetition counter for one joint angle on one side.
 *
 *   rest --(angle > enter and rising faster than minVelocity)--> up
 *   up   --(angle drops reversalDeg below the peak)------------> down
 *   down --(angle rises above the peak again)------------------> up     (it was a wobble)
 *   down --(angle < exit)--------------------------------------> rest   (rep complete if it passes
 *                                                                        the peak and duration checks)
 *
 * The gap between enter and exit is hysteresis: noise around one threshold cannot start and end
 * reps. The angle is One-Euro filtered first and the velocity is taken from the filtered angle.
 */
import { OneEuroFilter } from "../filters/oneEuro";
import type { RepThresholds, Side } from "./movements";

export type RepPhase = "rest" | "up" | "down";

export interface Rep {
  side: Side;
  /** 1-based count on this side. */
  index: number;
  /** Time (ms) the angle crossed `enter` going up. */
  startT: number;
  /** Time (ms) of the peak angle. */
  peakT: number;
  /** Time (ms) the angle crossed `exit` going down. */
  endT: number;
  durationMs: number;
  /** Start -> peak (ms). */
  upMs: number;
  /** Peak -> end (ms). */
  downMs: number;
  /** Highest angle reached (deg): the range of motion in the clinical sense. */
  peak: number;
  /** Lowest angle at rest before the rep (deg). */
  trough: number;
  /** peak - trough (deg): the excursion of this rep. */
  rom: number;
}

/** How far (deg) below the peak the angle must fall before the rep counts as coming down. */
const REVERSAL_DEG = 5;
/** A detection gap longer than this (ms) abandons the rep in progress. */
const MAX_GAP_MS = 500;
/** Angle filter: smooths landmark jitter at rest, follows a brisk rep with little lag. */
const ANGLE_FILTER = { minCutoff: 1.0, beta: 0.02, dCutoff: 1.0 };
/** Velocity smoothing time constant (ms). */
const VELOCITY_TAU_MS = 80;

export class RepCounter {
  private phaseNow: RepPhase = "rest";
  private filter = new OneEuroFilter(ANGLE_FILTER);
  private lastT = -Infinity;
  private lastAngle: number | null = null;
  private velocity = 0;
  private trough = Infinity;
  private startT = 0;
  private peak = -Infinity;
  private peakT = 0;
  private count = 0;

  constructor(
    private readonly thresholds: RepThresholds,
    readonly side: Side,
  ) {}

  get phase(): RepPhase {
    return this.phaseNow;
  }

  /** Number of reps counted so far. */
  get reps(): number {
    return this.count;
  }

  /** The filtered angle of the last frame (deg), or null before the first measurement. */
  get angle(): number | null {
    return this.lastAngle;
  }

  /**
   * Feed one measurement. `angle` is null when the joint was not visible.
   * Returns the rep that this sample completed, if any.
   */
  push(t: number, angle: number | null): Rep | null {
    if (angle === null) {
      if (t - this.lastT > MAX_GAP_MS) this.abandon();
      return null;
    }
    if (t - this.lastT > MAX_GAP_MS) {
      this.abandon();
      this.filter.reset();
      this.lastAngle = null;
    }
    const a = this.filter.filter(angle, t / 1000);
    if (this.lastAngle !== null && t > this.lastT) {
      const dt = t - this.lastT;
      const raw = ((a - this.lastAngle) / dt) * 1000;
      const k = dt / (VELOCITY_TAU_MS + dt);
      this.velocity += k * (raw - this.velocity);
    }
    this.lastAngle = a;
    this.lastT = t;
    return this.step(t, a);
  }

  private abandon(): void {
    this.phaseNow = "rest";
    this.trough = Infinity;
    this.velocity = 0;
  }

  private step(t: number, a: number): Rep | null {
    const th = this.thresholds;
    switch (this.phaseNow) {
      case "rest":
        this.trough = Math.min(this.trough, a);
        if (a > th.enter && this.velocity > th.minVelocity) {
          this.phaseNow = "up";
          this.startT = t;
          this.peak = a;
          this.peakT = t;
        }
        return null;
      case "up":
        if (a > this.peak) {
          this.peak = a;
          this.peakT = t;
        } else if (a < this.peak - REVERSAL_DEG) {
          this.phaseNow = "down";
        }
        return null;
      case "down":
        if (a > this.peak) {
          this.phaseNow = "up";
          this.peak = a;
          this.peakT = t;
          return null;
        }
        if (a >= th.exit) return null;
        return this.complete(t);
    }
  }

  private complete(t: number): Rep | null {
    const th = this.thresholds;
    const trough = Number.isFinite(this.trough) ? this.trough : th.exit;
    const duration = t - this.startT;
    this.phaseNow = "rest";
    this.trough = Infinity;
    if (this.peak < th.minPeak || duration < th.minDurationMs || duration > th.maxDurationMs) return null;
    this.count++;
    return {
      side: this.side,
      index: this.count,
      startT: this.startT,
      peakT: this.peakT,
      endT: t,
      durationMs: duration,
      upMs: this.peakT - this.startT,
      downMs: t - this.peakT,
      peak: this.peak,
      trough,
      rom: this.peak - trough,
    };
  }
}
