/** Small descriptive statistics used by the live readouts and the on-device benchmark. */

/** Linear-interpolated percentile (p in 0..100) of a sample; NaN for an empty one. */
export function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return Number.NaN;
  const s = [...values].sort((a, b) => a - b);
  const pos = ((s.length - 1) * p) / 100;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export function median(values: readonly number[]): number {
  return percentile(values, 50);
}

/**
 * Rolling rate of events per second over the last `windowMs`, from their timestamps.
 * Used for the live fps readout: it counts frames actually processed, not frames shown.
 */
export class RateMeter {
  private times: number[] = [];

  constructor(private readonly windowMs = 1000) {}

  tick(nowMs: number): void {
    this.times.push(nowMs);
    while (this.times.length > 1 && this.times[0] < nowMs - this.windowMs) this.times.shift();
  }

  /** Events per second, or null until two events fall in the window. */
  get rate(): number | null {
    const n = this.times.length;
    if (n < 2) return null;
    const span = this.times[n - 1] - this.times[0];
    return span > 0 ? ((n - 1) * 1000) / span : null;
  }

  reset(): void {
    this.times = [];
  }
}
