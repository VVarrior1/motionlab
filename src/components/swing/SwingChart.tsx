"use client";

import { useMemo, useRef } from "react";
import { SWING_EVENTS, type SwingEvents, type SwingSeries } from "@/engine";
import { EVENT_LABELS } from "@/lib/swingDisplay";
import { useElementSize } from "@/lib/useElementSize";

interface Props {
  series: SwingSeries;
  events: SwingEvents;
  frame: number;
  onSeek: (frame: number) => void;
}

const PANEL_H = 84;
const GAP = 22;
const PAD_LEFT = 36;
const PAD_RIGHT = 8;
const AXIS_H = 18;
/** Strip above the panels for the event numbers, clear of the panel titles. */
const EVENT_ROW = 14;

interface Panel {
  key: string;
  title: string;
  unit: string;
  values: (number | null)[];
}

function extent(values: (number | null)[]): [number, number] {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) {
    if (v === null || !Number.isFinite(v)) continue;
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  if (!Number.isFinite(lo)) return [0, 1];
  return lo === hi ? [lo - 1, hi + 1] : [lo, hi];
}

/** Path with breaks where the value is missing. */
function linePath(values: (number | null)[], x: (i: number) => number, y: (v: number) => number): string {
  let d = "";
  let pen = false;
  values.forEach((v, i) => {
    if (v === null || !Number.isFinite(v)) {
      pen = false;
      return;
    }
    d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
    pen = true;
  });
  return d;
}

/**
 * Hand speed and hand height over time, as two stacked panels on one time axis (two units on one
 * axis would invite reading one line against the other's scale).
 */
export function SwingChart({ series, events, frame, onSeek }: Props) {
  const boxRef = useRef<HTMLDivElement>(null);
  const { width } = useElementSize(boxRef);
  const n = series.t.length;
  const t0 = series.t[0] ?? 0;
  const tEnd = series.t[n - 1] ?? 1;
  const plotW = Math.max(10, width - PAD_LEFT - PAD_RIGHT);
  const x = (i: number) => PAD_LEFT + ((series.t[i] - t0) / Math.max(1, tEnd - t0)) * plotW;

  const panels: Panel[] = useMemo(
    () => [
      { key: "speed", title: "Hand speed", unit: "torso lengths / s", values: series.handSpeed },
      { key: "height", title: "Hand height above hips", unit: "torso lengths", values: series.handHeight },
    ],
    [series],
  );

  const height = EVENT_ROW + panels.length * (PANEL_H + GAP) + AXIS_H;
  const seconds: number[] = [];
  for (let s = 0; s <= (tEnd - t0) / 1000 + 1e-9; s += 1) seconds.push(s);

  const onClick = (clientX: number) => {
    const el = boxRef.current;
    if (!el || n === 0) return;
    const r = el.getBoundingClientRect();
    const t = t0 + ((clientX - r.left - PAD_LEFT) / plotW) * (tEnd - t0);
    let best = 0;
    for (let i = 1; i < n; i++) if (Math.abs(series.t[i] - t) < Math.abs(series.t[best] - t)) best = i;
    onSeek(best);
  };

  return (
    <div ref={boxRef} className="w-full">
      {width > 0 && (
        <svg
          width={width}
          height={height}
          className="block cursor-crosshair select-none"
          onClick={(e) => onClick(e.clientX)}
          role="img"
          aria-label="Hand speed and hand height over the clip, with the eight swing events marked"
        >
          {panels.map((p, k) => {
            const top = EVENT_ROW + k * (PANEL_H + GAP) + 16;
            const [lo, hi] = extent(p.values);
            const y = (v: number) => top + PANEL_H - ((v - lo) / (hi - lo)) * PANEL_H;
            return (
              <g key={p.key}>
                <text x={PAD_LEFT} y={top - 5} className="fill-muted text-[12px]">
                  {p.title} <tspan className="fill-faint">({p.unit})</tspan>
                </text>
                <rect x={PAD_LEFT} y={top} width={plotW} height={PANEL_H} className="fill-panel" />
                <text x={PAD_LEFT - 6} y={top + 10} textAnchor="end" className="num fill-faint text-[11px]">
                  {hi.toFixed(1)}
                </text>
                <text x={PAD_LEFT - 6} y={top + PANEL_H} textAnchor="end" className="num fill-faint text-[11px]">
                  {lo.toFixed(1)}
                </text>
                {lo < 0 && hi > 0 && (
                  <line x1={PAD_LEFT} x2={PAD_LEFT + plotW} y1={y(0)} y2={y(0)} className="stroke-line" strokeDasharray="2 3" />
                )}
                {events.frames.map((f, i) => (
                  <line key={SWING_EVENTS[i]} x1={x(f)} x2={x(f)} y1={top} y2={top + PANEL_H} className="stroke-band" />
                ))}
                <path d={linePath(p.values, x, y)} fill="none" className="stroke-ink" strokeWidth={1.5} strokeLinejoin="round" />
              </g>
            );
          })}
          {events.frames.map((f, i) => (
            <text key={SWING_EVENTS[i]} x={x(f)} y={10} textAnchor="middle" className="num fill-faint text-[11px]">
              <title>{EVENT_LABELS[SWING_EVENTS[i]]}</title>
              {i + 1}
            </text>
          ))}
          {seconds.map((s) => {
            const sx = PAD_LEFT + ((s * 1000) / Math.max(1, tEnd - t0)) * plotW;
            return (
              <text key={s} x={sx} y={height - 4} textAnchor="middle" className="num fill-faint text-[11px]">
                {s} s
              </text>
            );
          })}
          {n > 0 && (
            <line
              x1={x(frame)}
              x2={x(frame)}
              y1={EVENT_ROW + 16}
              y2={height - AXIS_H}
              className="stroke-signal"
              strokeWidth={1.5}
            />
          )}
        </svg>
      )}
    </div>
  );
}
