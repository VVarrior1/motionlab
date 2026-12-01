/**
 * The offline benchmark results (src/data/benchmark.json), typed. Every number may be null until
 * the evaluation has been run; the page shows "pending" for those rather than a guess.
 */
import data from "../data/benchmark.json";

type Num = number | null;

export interface BenchmarkModel {
  name: string;
  /** Percentage of correctly located events (0..100). */
  pce: Num;
  params: Num;
  input: string | null;
  note: string | null;
  sourceUrl: string | null;
}

export interface BenchmarkData {
  dataset: { name: string | null; clips: Num; licence: string | null; url: string | null };
  protocol: string | null;
  models: BenchmarkModel[];
  perEvent: { event: string; pce: Num; maeFrames: Num }[];
  byView: { view: string; pce: Num }[];
  bySpeed: { label: string; pce: Num }[];
  pose: { model: string | null; backend: string | null };
  notes: string[];
}

export const BENCHMARK = data as BenchmarkData;

export const PENDING = "pending";

export function pct(v: Num): string {
  return v === null ? PENDING : `${v.toFixed(1)}%`;
}

export function num(v: Num, digits = 0): string {
  return v === null ? PENDING : v.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits });
}
