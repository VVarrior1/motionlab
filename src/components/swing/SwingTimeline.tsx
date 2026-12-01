"use client";

import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { SWING_EVENTS, type SwingEvents } from "@/engine";
import { EVENT_LABELS, phaseAt, phaseSpans, type PhaseSpan } from "@/lib/swingDisplay";
import { useElementSize } from "@/lib/useElementSize";

interface Props {
  frameCount: number;
  frame: number;
  events: SwingEvents;
  /** Frame timestamps (ms). */
  times: readonly number[];
  onSeek: (frame: number) => void;
}

const PHASE_FILL: Record<PhaseSpan["id"], string> = {
  backswing: "bg-band",
  downswing: "bg-muted/70",
  "follow-through": "bg-line",
};

/** Minimum horizontal gap (px) between event numbers before the next one drops to a second row. */
const LABEL_GAP = 16;

/** Row (0 or 1) for each label at these x positions, so neighbours closer than LABEL_GAP alternate. */
function staggerRows(xs: readonly number[]): number[] {
  let lastOnRow0 = -Infinity;
  return xs.map((x) => {
    if (x - lastOnRow0 >= LABEL_GAP) {
      lastOnRow0 = x;
      return 0;
    }
    return 1;
  });
}

/** Scrubber: phase bands, the eight event markers and the playhead. */
export function SwingTimeline({ frameCount, frame, events, times, onSeek }: Props) {
  const trackRef = useRef<HTMLDivElement>(null);
  const { width } = useElementSize(trackRef);
  const last = Math.max(1, frameCount - 1);
  const pct = (i: number) => (i / last) * 100;

  const frameFromPointer = (clientX: number) => {
    const el = trackRef.current;
    if (!el) return frame;
    const r = el.getBoundingClientRect();
    return Math.round(Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * last);
  };

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    onSeek(frameFromPointer(e.clientX));
  };
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) onSeek(frameFromPointer(e.clientX));
  };
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    // Arrow keys and 1-8 are handled page-wide by the result view; the slider adds Home/End.
    if (e.key === "Home") onSeek(0);
    else if (e.key === "End") onSeek(last);
    else return;
    e.preventDefault();
  };

  // Stagger event numbers that would collide on a narrow screen.
  const markers = staggerRows(events.frames.map((f) => (f / last) * width)).map((row, i) => ({
    f: events.frames[i],
    i,
    row,
  }));

  const spans = phaseSpans(events);
  const seconds = (a: number, b: number) => ((times[b] - times[a]) / 1000).toFixed(2);

  return (
    <div>
      <div className="relative h-9">
        {markers.map(({ f, i, row }) => (
          <button
            key={SWING_EVENTS[i]}
            type="button"
            onClick={() => onSeek(f)}
            className={`num absolute -translate-x-1/2 px-1 text-[12px] leading-4 ${
              frame === f ? "text-ink" : "text-faint hover:text-ink"
            }`}
            style={{ left: `${pct(f)}%`, top: row === 0 ? 18 : 0 }}
            aria-label={`Jump to ${EVENT_LABELS[SWING_EVENTS[i]]} (key ${i + 1})`}
            title={EVENT_LABELS[SWING_EVENTS[i]]}
          >
            {i + 1}
          </button>
        ))}
      </div>
      <div
        ref={trackRef}
        role="slider"
        tabIndex={0}
        aria-label="Swing timeline"
        aria-valuemin={0}
        aria-valuemax={last}
        aria-valuenow={frame}
        aria-valuetext={`Frame ${frame + 1} of ${frameCount}, ${phaseAt(frame, events)}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onKeyDown={onKeyDown}
        className="relative h-8 cursor-pointer touch-none rounded-sm bg-panel"
      >
        {spans.map((s) => (
          <div
            key={s.id}
            className={`absolute inset-y-0 ${PHASE_FILL[s.id]}`}
            style={{ left: `${pct(s.from)}%`, width: `${pct(s.to) - pct(s.from)}%` }}
          />
        ))}
        {events.frames.map((f, i) => (
          <div key={SWING_EVENTS[i]} className="absolute inset-y-0 w-px bg-canvas/80" style={{ left: `${pct(f)}%` }} />
        ))}
        <div className="pointer-events-none absolute -inset-y-1 w-0.5 -translate-x-1/2 bg-signal" style={{ left: `${pct(frame)}%` }} />
      </div>
      <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[13px] text-muted">
        {spans.map((s) => (
          <li key={s.id} className="flex items-center gap-2">
            <span className={`inline-block h-2.5 w-2.5 rounded-[2px] ${PHASE_FILL[s.id]}`} aria-hidden />
            {s.label}
            <span className="num text-ink">{seconds(s.from, s.to)} s</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
