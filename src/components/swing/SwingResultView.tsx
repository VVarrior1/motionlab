"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { SWING_EVENTS, type MetricId } from "@/engine";
import type { SwingResult } from "@/lib/swingSession";
import { phaseAt } from "@/lib/swingDisplay";
import { SwingStage } from "./SwingStage";
import { SwingTimeline } from "./SwingTimeline";
import { SwingFilmstrip } from "./SwingFilmstrip";
import { SwingChart } from "./SwingChart";
import { TempoPanel } from "./TempoPanel";
import { MetricList } from "./MetricList";

const RATES = [0.25, 0.5, 1] as const;
const TEMPO_IDS: readonly MetricId[] = ["backswing_time", "downswing_time", "tempo_ratio"];

const VIEW_LABEL = { "face-on": "Face-on", "down-the-line": "Down the line", unknown: "Unknown" } as const;
const HAND_LABEL = { right: "right-handed", left: "left-handed", unknown: "handedness unknown" } as const;

interface Props {
  result: SwingResult;
  /** Label and handler of the button that leaves the result ("New clip", "Swing again"). */
  againLabel: string;
  onAgain: () => void;
}

function isTyping(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName));
}

export function SwingResultView({ result, againLabel, onAgain }: Props) {
  const { analysis, source } = result;
  const { track, events, tempo, view } = analysis;
  const n = track.frames.length;
  const [frame, setFrame] = useState(events.frames[0]);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState<number>(0.5);
  const stopRef = useRef<(() => void) | null>(null);

  const pause = useCallback(() => {
    stopRef.current?.();
    stopRef.current = null;
    setPlaying(false);
  }, []);

  const playFrom = useCallback(
    (from: number, r: number) => {
      stopRef.current?.();
      setPlaying(true);
      stopRef.current = source.play(from, n - 1, r, setFrame, () => {
        stopRef.current = null;
        setPlaying(false);
      });
    },
    [source, n],
  );

  const seek = useCallback(
    (i: number) => {
      pause();
      setFrame(Math.max(0, Math.min(n - 1, i)));
    },
    [pause, n],
  );

  const togglePlay = () => {
    if (playing) pause();
    else playFrom(frame >= n - 1 ? events.frames[0] : frame, rate);
  };

  const changeRate = (r: number) => {
    setRate(r);
    if (playing) playFrom(frame, r);
  };

  useEffect(() => () => stopRef.current?.(), []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const step = (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1);
        setFrame((f) => Math.max(0, Math.min(n - 1, f + step)));
        stopRef.current?.();
        stopRef.current = null;
        setPlaying(false);
      } else if (/^[1-8]$/.test(e.key)) {
        e.preventDefault();
        seek(events.frames[Number(e.key) - 1]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [n, events, seek]);

  const byId = useMemo(() => new Map(analysis.metrics.map((m) => [m.id, m])), [analysis.metrics]);
  const positions = useMemo(() => analysis.metrics.filter((m) => !TEMPO_IDS.includes(m.id)), [analysis.metrics]);
  const slowMotion = result.knownSlowMotion || tempo.possiblySlowMotion;
  const tSec = (track.frames[frame].t - track.frames[0].t) / 1000;
  const detectedPct = (100 * result.detectedFrames) / result.totalFrames;

  return (
    <div
      className="mx-auto max-w-[1440px] px-4 pt-5 sm:px-6"
      data-result="swing"
      data-frames={result.totalFrames}
      data-detected={result.detectedFrames}
      data-events={events.frames.join(",")}
      data-event-source={analysis.eventSource}
      data-tempo={tempo.ratio}
      data-backswing={tempo.backswingS}
      data-downswing={tempo.downswingS}
      data-view={view.view}
      data-backend={result.backend}
      data-fps={result.fps}
    >
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <h1 className="text-[20px] font-semibold [font-stretch:110%]">{result.title}</h1>
        <p className="text-[13px] text-muted">
          {VIEW_LABEL[view.view]} view, {HAND_LABEL[view.handedness]} (detected)
        </p>
        <button
          type="button"
          onClick={() => {
            pause();
            onAgain();
          }}
          className="ml-auto rounded-sm border border-line bg-raised px-3 py-1.5 text-[13px] hover:border-muted"
        >
          {againLabel}
        </button>
      </div>

      <div className="mt-4 flex flex-col gap-5 lg:grid lg:grid-cols-[minmax(0,1fr)_380px] lg:items-start lg:gap-6">
        <div className="contents lg:flex lg:flex-col lg:gap-5">
          <div className="order-1">
            <SwingStage source={source} track={track} events={events} frame={frame} playing={playing} />
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2">
              <button
                type="button"
                onClick={togglePlay}
                aria-label={playing ? "Pause" : "Play"}
                className="flex h-9 w-9 items-center justify-center rounded-sm bg-ink text-canvas hover:bg-white"
              >
                {playing ? (
                  <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden>
                    <rect x="2" y="1" width="3.5" height="12" fill="currentColor" />
                    <rect x="8.5" y="1" width="3.5" height="12" fill="currentColor" />
                  </svg>
                ) : (
                  <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden>
                    <path d="M3 1l10 6-10 6z" fill="currentColor" />
                  </svg>
                )}
              </button>
              <div role="group" aria-label="Playback speed" className="flex rounded-sm border border-line">
                {RATES.map((r) => (
                  <button
                    key={r}
                    type="button"
                    aria-pressed={rate === r}
                    onClick={() => changeRate(r)}
                    className={`num px-2.5 py-1.5 text-[13px] ${rate === r ? "bg-raised text-ink" : "text-muted hover:text-ink"}`}
                  >
                    {r}×
                  </button>
                ))}
              </div>
              <div className="flex gap-1">
                <button type="button" onClick={() => seek(frame - 1)} aria-label="Previous frame" className="rounded-sm border border-line px-2.5 py-1.5 text-[13px] text-muted hover:text-ink">
                  ‹
                </button>
                <button type="button" onClick={() => seek(frame + 1)} aria-label="Next frame" className="rounded-sm border border-line px-2.5 py-1.5 text-[13px] text-muted hover:text-ink">
                  ›
                </button>
              </div>
              <p className="num text-[13px] text-muted" aria-live="off">
                <span className="text-ink">{phaseAt(frame, events)}</span>
                <span className="ml-3">
                  frame {frame + 1} / {n}
                </span>
                <span className="ml-3">{tSec.toFixed(2)} s</span>
              </p>
            </div>
          </div>
          <div className="order-2">
            <SwingTimeline frameCount={n} frame={frame} events={events} times={track.frames.map((f) => f.t)} onSeek={seek} />
            <p className="mt-2 hidden text-[12px] text-faint sm:block">
              Arrow keys step one frame (Shift for ten). Keys 1 to 8 jump to an event.
            </p>
          </div>
          <div className="order-4">
            <h2 className="mb-2 text-[14px] text-muted">Event frames</h2>
            <SwingFilmstrip source={source} track={track} events={events} frame={frame} onSeek={seek} />
          </div>
          <div className="order-5">
            <SwingChart series={analysis.series} events={events} frame={frame} onSeek={seek} />
          </div>
        </div>

        <div className="contents lg:flex lg:flex-col lg:gap-5">
          <div className="order-3">
            <TempoPanel
              tempo={tempo}
              ratioMetric={byId.get("tempo_ratio")}
              backswingMetric={byId.get("backswing_time")}
              downswingMetric={byId.get("downswing_time")}
              fps={result.fps}
              slowMotion={slowMotion}
            />
          </div>
          <div className="order-6">
            <MetricList metrics={positions} viewLabel={VIEW_LABEL[view.view]} />
          </div>
          <dl className="order-7 grid grid-cols-2 gap-x-4 gap-y-2 rounded-md border border-line p-4 text-[13px]">
            <dt className="text-muted">Events from</dt>
            <dd title={analysis.modelError ?? undefined}>
              {analysis.eventSource === "model" ? "event model" : "rule-based fallback"}
            </dd>
            <dt className="text-muted">Pose found</dt>
            <dd className="num">
              {result.detectedFrames} of {result.totalFrames} frames ({detectedPct.toFixed(0)}%)
            </dd>
            <dt className="text-muted">Frame rate</dt>
            <dd className="num">
              {result.fps.toFixed(result.fps % 1 ? 2 : 0)} fps{result.fpsMeasured ? "" : " (assumed)"}
            </dd>
            <dt className="text-muted">Pose backend</dt>
            <dd>{result.backend}</dd>
            {analysis.quality.commonHint && (
              <>
                <dt className="text-muted">Most frequent tracking issue</dt>
                <dd>{analysis.quality.commonHint}</dd>
              </>
            )}
          </dl>
          {analysis.modelError && (
            <p className="order-8 text-[12px] text-faint">Event model not used: {analysis.modelError}</p>
          )}
        </div>
      </div>
      <p className="sr-only" aria-live="polite">
        {SWING_EVENTS.length} events found. Tempo {tempo.ratio.toFixed(1)} to 1.
      </p>
    </div>
  );
}
