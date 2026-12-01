"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  MOVEMENT_LIST,
  MOVEMENTS,
  PoseSmoother,
  RangeSession,
  type MovementId,
  type RangeSummary,
  type RepPhase,
  type SessionRep,
  type Side,
} from "@/engine";
import { defaultFacing, openCamera, playStream, stopCamera, type Facing } from "@/pose/camera";
import { startLiveFeed } from "@/pose/liveFeed";
import { createPoseRuntime, preloadPose, type Backend, type PoseRuntime } from "@/pose/runtime";
import { openVideo } from "@/pose/videoFile";
import { paintLive } from "@/lib/draw";
import { drawAngleArcs } from "@/lib/rangeOverlay";
import { RANGE_SAMPLES, viewName, type SampleClip } from "@/lib/samples";
import { LiveReadout } from "@/components/live/LiveReadout";
import { CompensationFlags, RangeSummaryPanel, RepBars, RepCounts, scaleMax } from "./RangePanels";

type Source = { kind: "camera"; facing: Facing } | { kind: "sample"; sample: SampleClip };

type Status =
  | { kind: "idle" }
  | { kind: "starting" }
  | { kind: "running" }
  | { kind: "ended" }
  | { kind: "error"; message: string };

interface Live {
  angles: Record<Side, number | null>;
  hint: string | null;
  ms: number | null;
  fps: number | null;
}

const NO_ANGLES: Record<Side, number | null> = { left: null, right: null };
const READOUT_INTERVAL_MS = 150;

/** The Range program: live joint angle, reps and a set summary for one movement at a time. */
export function RangeWorkspace() {
  const [movementId, setMovementId] = useState<MovementId>("shoulder-abduction");
  const [source, setSource] = useState<Source | null>(null);
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [reps, setReps] = useState<SessionRep[]>([]);
  const [summary, setSummary] = useState<RangeSummary | null>(null);
  const [live, setLive] = useState<Live>({ angles: NO_ANGLES, hint: null, ms: null, fps: null });
  const [backend, setBackend] = useState<Backend | null>(null);
  const [run, setRun] = useState(0);
  /** CSS aspect ratio of the stage: the source's once known, 16:9 before. */
  const [aspect, setAspect] = useState("16 / 9");
  const [unfinished, setUnfinished] = useState<Record<Side, boolean>>({ left: false, right: false });

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const runtimeRef = useRef<Promise<PoseRuntime> | null>(null);
  const sessionRef = useRef<RangeSession | null>(null);
  const dimsRef = useRef<{ w: number; h: number } | null>(null);
  const movementRef = useRef<MovementId>(movementId);

  const movement = MOVEMENTS[movementId];

  /** A fresh set for the current movement; the model, camera and video keep running. */
  const newSession = useCallback(() => {
    const dims = dimsRef.current;
    sessionRef.current = dims ? new RangeSession(MOVEMENTS[movementRef.current], dims.w, dims.h) : null;
    setReps([]);
    setSummary(null);
  }, []);

  useEffect(() => {
    preloadPose();
    return () => {
      const pending = runtimeRef.current;
      runtimeRef.current = null;
      void pending?.then((r) => r.close(), () => undefined);
    };
  }, []);

  const selectMovement = (id: MovementId) => {
    movementRef.current = id;
    setMovementId(id);
    newSession();
  };

  /** (Re)start a source; `run` makes the same source start again from the top. */
  const start = (next: Source) => {
    setStatus({ kind: "starting" });
    setUnfinished({ left: false, right: false });
    setSource(next);
    setRun((r) => r + 1);
  };

  useEffect(() => {
    if (!source) return;
    let cancelled = false;
    let stopFeed: (() => void) | null = null;
    let stream: MediaStream | null = null;
    let video: HTMLVideoElement | null = null;

    (async () => {
      try {
        runtimeRef.current ??= createPoseRuntime();
        const runtime = await runtimeRef.current;
        let mirror = false;
        if (source.kind === "camera") {
          const cam = await openCamera(source.facing);
          if (cancelled) return stopCamera(cam.stream);
          stream = cam.stream;
          mirror = cam.mirror;
          video = document.createElement("video");
          await playStream(video, cam.stream);
        } else {
          video = await openVideo(source.sample.src);
          if (cancelled) return;
        }
        const v = video;
        dimsRef.current = { w: v.videoWidth, h: v.videoHeight };
        setAspect(`${v.videoWidth} / ${v.videoHeight}`);
        newSession();
        setBackend(runtime.backend);
        const display = new PoseSmoother({}, v.videoWidth / v.videoHeight);
        let lastReadout = 0;
        let lastPhase: Record<Side, RepPhase> = { left: "rest", right: "rest" };

        stopFeed = startLiveFeed(
          v,
          runtime,
          ({ frame, inferenceMs, fps }) => {
            const session = sessionRef.current;
            if (!session) return;
            const update = session.push(frame);
            lastPhase = update.phase;
            const canvas = canvasRef.current;
            if (canvas) {
              // The arc is drawn on the display-smoothed pose; its number is the engine's filtered angle.
              const shown = display.push(frame);
              const painted = paintLive(canvas, v, shown, mirror);
              if (painted) drawAngleArcs(painted.ctx, shown, painted.rect, session.movement, update.angles);
            }
            if (update.newReps.length) {
              setReps([...session.reps]);
              setSummary(session.summary());
            }
            const now = performance.now();
            if (now - lastReadout > READOUT_INTERVAL_MS) {
              lastReadout = now;
              // The session's quality check needs both sides of the body. Side-on movements hide the far
              // side by design, so once one side is measured its hint ("knees hard to see") is noise.
              const sideOnMeasuring =
                session.movement.camera === "side" && (update.angles.left !== null || update.angles.right !== null);
              const hint = !frame.ok ? "No one in view." : sideOnMeasuring ? null : update.quality.hint;
              setLive({ angles: update.angles, hint, ms: inferenceMs, fps });
            }
          },
          { clock: source.kind === "camera" ? "wall" : "media" },
        );
        if (source.kind === "sample") {
          v.addEventListener("ended", () => {
            stopFeed?.();
            // A rep still under way when the clip stops is not counted (it never came back down),
            // but it is shown, so the count does not look like a missed rep.
            const phase = lastPhase;
            setUnfinished({ left: phase.left !== "rest", right: phase.right !== "rest" });
            setStatus({ kind: "ended" });
          }, { once: true });
          await v.play();
        }
        if (!cancelled) setStatus({ kind: "running" });
      } catch (err) {
        if (!cancelled) setStatus({ kind: "error", message: err instanceof Error ? err.message : String(err) });
      }
    })();

    return () => {
      cancelled = true;
      stopFeed?.();
      stopCamera(stream);
      if (video) {
        video.pause();
        video.removeAttribute("src");
        video.srcObject = null;
      }
    };
  }, [source, run, newSession]);

  const startSample = (sample: SampleClip) => {
    if (sample.movement) selectMovement(sample.movement);
    start({ kind: "sample", sample });
  };

  const counts: Record<Side, number> = {
    left: reps.filter((r) => r.side === "left").length,
    right: reps.filter((r) => r.side === "right").length,
  };
  const max = scaleMax(movement, reps);
  const active = source !== null;

  return (
    <div
      className="mx-auto max-w-[1440px] px-4 pt-8 sm:px-6"
      data-range-status={status.kind}
      data-reps-left={counts.left}
      data-reps-right={counts.right}
      data-unfinished-left={unfinished.left}
      data-unfinished-right={unfinished.right}
      data-backend={backend ?? ""}
    >
      <h1 className="text-[26px] font-semibold leading-tight tracking-[-0.01em] [font-stretch:110%]">Range of motion</h1>
      <p className="mt-2 max-w-[60ch] text-muted">
        Measures one joint angle live, counts reps on each side and compares the range with normal adult values. Pick the
        movement, then use the camera or a sample clip.
      </p>

      {/* min-w-0: a fieldset is min-content wide by default, which would let the chip row widen the page. */}
      <fieldset className="mt-6 min-w-0">
        <legend className="text-[14px] text-muted">Movement</legend>
        <div className="-mx-4 mt-2 flex gap-2 overflow-x-auto px-4 pb-1 sm:mx-0 sm:flex-wrap sm:px-0">
          {MOVEMENT_LIST.map((m) => (
            <label
              key={m.id}
              className={`relative shrink-0 cursor-pointer rounded-sm border px-3 py-1.5 text-[14px] has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-ink ${
                m.id === movementId ? "border-ink bg-raised" : "border-line text-muted hover:text-ink"
              }`}
            >
              <input type="radio" name="movement" value={m.id} checked={m.id === movementId} onChange={() => selectMovement(m.id)} className="sr-only" />
              {m.name}
            </label>
          ))}
        </div>
      </fieldset>

      <div className="mt-4 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => start({ kind: "camera", facing: source?.kind === "camera" ? source.facing : defaultFacing() })}
          className="rounded-sm bg-ink px-4 py-2 text-[14px] font-medium text-canvas hover:bg-white"
        >
          Use camera
        </button>
        {RANGE_SAMPLES.map((s) => (
          <button
            key={s.id}
            type="button"
            onClick={() => startSample(s)}
            className="rounded-sm border border-line bg-raised px-3 py-2 text-[14px] hover:border-muted"
          >
            Sample: {s.movement ? MOVEMENTS[s.movement].name.toLowerCase() : s.id}, {viewName(s.view).toLowerCase()}
          </button>
        ))}
        {active && (
          <>
            <button type="button" onClick={newSession} className="rounded-sm border border-line px-3 py-2 text-[14px] text-muted hover:text-ink">
              Reset count
            </button>
            {source.kind === "camera" && (
              <button
                type="button"
                onClick={() => start({ kind: "camera", facing: source.facing === "user" ? "environment" : "user" })}
                className="rounded-sm border border-line px-3 py-2 text-[14px] text-muted hover:text-ink"
              >
                Flip camera
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                setSource(null);
                setStatus({ kind: "idle" });
              }}
              className="rounded-sm border border-line px-3 py-2 text-[14px] text-muted hover:text-ink"
            >
              Stop
            </button>
          </>
        )}
      </div>

      <div className="mt-5 flex flex-col gap-5 lg:grid lg:grid-cols-[minmax(0,1fr)_400px] lg:items-start lg:gap-6">
        <div>
          <div className="relative max-h-[66vh] w-full overflow-hidden rounded-md bg-black" style={{ aspectRatio: aspect }}>
            <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" role="img" aria-label="Video with the skeleton and the measured joint angle" />
            {!active && (
              <p className="absolute inset-0 flex items-center justify-center px-6 text-center text-[14px] text-faint">
                {movement.setup}
              </p>
            )}
          </div>
          <div className="mt-3 flex flex-wrap items-start gap-x-6 gap-y-2">
            <p role="status" className="min-w-[16rem] flex-1 text-[14px] text-muted">
              {status.kind === "starting" && "Starting…"}
              {status.kind === "error" && <span className="text-warn">{status.message}</span>}
              {status.kind === "ended" && "Clip finished. The summary is complete."}
              {status.kind === "running" && (live.hint ?? movement.setup)}
              {status.kind === "idle" && `Setup: ${movement.setup}`}
            </p>
            {active && <LiveReadout inferenceMs={live.ms} fps={live.fps} backend={backend} />}
          </div>
          {status.kind === "ended" && source?.kind === "sample" && (
            <button type="button" onClick={() => start(source)} className="mt-3 rounded-sm border border-line bg-raised px-3 py-1.5 text-[13px] hover:border-muted">
              Play again
            </button>
          )}
        </div>

        <section aria-labelledby="set-title" className="space-y-5 rounded-md border border-line bg-panel p-4 sm:p-5">
          <h2 id="set-title" className="text-[14px] text-muted">
            {status.kind === "ended" ? "Set summary" : "This set"}, {movement.name.toLowerCase()}
          </h2>
          <RepCounts counts={counts} angles={live.angles} unfinished={status.kind === "ended" ? unfinished : null} />
          {summary && <RangeSummaryPanel summary={summary} movement={movement} max={max} />}
          <RepBars reps={reps} max={max} />
          <CompensationFlags reps={reps} />
          <p className="text-[12px] text-faint">
            Angles are measured {movement.angle.space === "2d" ? "in the camera image, so stand as the setup describes" : "from 3D landmarks"}. A
            rep counts once the joint moves past {movement.rep.enter}° and back below {movement.rep.exit}°, peaking at {movement.rep.minPeak}° or more.
          </p>
        </section>
      </div>
    </div>
  );
}
