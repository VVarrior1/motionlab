"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { findSwingWindows, type PoseFrame, type PoseTrack, type SwingWindow } from "@/engine";
import { createPoseRuntime, preloadPose, type Backend } from "@/pose/runtime";
import { extractPoseTrack, openVideo } from "@/pose/videoFile";
import { paintLive } from "@/lib/draw";
import type { SampleClip } from "@/lib/samples";
import { LONG_CLIP_S, strongestSwing, swingFromVideo, type ClipContext, type SwingResult } from "@/lib/swingSession";
import { SwingSourcePicker } from "./SwingSourcePicker";
import { SwingResultView } from "./SwingResultView";
import { SwingCamera } from "./SwingCamera";

type View =
  | { kind: "pick-source" }
  | { kind: "working"; title: string; step: string; done: number; total: number; backend: Backend | null }
  | { kind: "choose-swing"; title: string; windows: SwingWindow[]; fps: number; best: number }
  | { kind: "result"; result: SwingResult }
  | { kind: "camera" }
  | { kind: "error"; message: string };

interface Pending {
  video: HTMLVideoElement;
  track: PoseTrack;
  ctx: ClipContext;
}

function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** The Swing program: source picker, analysis progress, result, and the camera flow. */
export function SwingWorkspace() {
  const [view, setView] = useState<View>({ kind: "pick-source" });
  const previewRef = useRef<HTMLCanvasElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const pendingRef = useRef<Pending | null>(null);
  const resultRef = useRef<SwingResult | null>(null);

  useEffect(() => {
    preloadPose();
    return () => {
      abortRef.current?.abort();
      resultRef.current?.source.dispose();
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, []);

  const showResult = useCallback((result: SwingResult) => {
    resultRef.current?.source.dispose();
    resultRef.current = result;
    setView({ kind: "result", result });
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    resultRef.current?.source.dispose();
    resultRef.current = null;
    pendingRef.current = null;
    setView({ kind: "pick-source" });
  }, []);

  const analyse = useCallback(
    async (src: string, title: string, origin: "sample" | "file", knownSlowMotion: boolean) => {
      abortRef.current?.abort();
      const abort = new AbortController();
      abortRef.current = abort;
      setView({ kind: "working", title, step: "Loading the pose model", done: 0, total: 0, backend: null });
      let close: (() => void) | null = null;
      try {
        const [runtime, video] = await Promise.all([createPoseRuntime(), openVideo(src)]);
        close = () => runtime.close();
        abort.signal.throwIfAborted();
        setView({ kind: "working", title, step: "Finding the pose in every frame", done: 0, total: 0, backend: runtime.backend });
        const onFrame = (k: number, total: number, frame: PoseFrame) => {
          const canvas = previewRef.current;
          if (canvas) paintLive(canvas, video, frame, false);
          setView({ kind: "working", title, step: "Finding the pose in every frame", done: k + 1, total, backend: runtime.backend });
        };
        const { track, fpsMeasured } = await extractPoseTrack(video, runtime, { onFrame, signal: abort.signal });
        const ctx: ClipContext = { title, origin, backend: runtime.backend, fpsMeasured, knownSlowMotion };
        const durationS = track.frames.length / track.fps;
        if (durationS <= LONG_CLIP_S) {
          showResult(swingFromVideo(video, track, null, ctx));
          return;
        }
        const windows = findSwingWindows(track);
        if (windows.length === 0) {
          throw new Error(
            `No swing was found in this ${durationS.toFixed(0)} s clip. The finder needs a full swing at real speed with the hands in view; trim the clip to one swing and try again.`,
          );
        }
        if (windows.length === 1) {
          showResult(swingFromVideo(video, track, windows[0], ctx));
          return;
        }
        pendingRef.current = { video, track, ctx };
        setView({ kind: "choose-swing", title, windows, fps: track.fps, best: strongestSwing(windows) });
      } catch (err) {
        if (abort.signal.aborted) return;
        setView({ kind: "error", message: describe(err) });
      } finally {
        close?.();
      }
    },
    [showResult],
  );

  const onSample = (s: SampleClip) => void analyse(s.src, `Sample, ${s.view === "face-on" ? "face-on" : "down the line"}`, "sample", s.slowMotion);

  const onFile = (file: File) => {
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    objectUrlRef.current = URL.createObjectURL(file);
    void analyse(objectUrlRef.current, file.name, "file", false);
  };

  const chooseSwing = (w: SwingWindow) => {
    const p = pendingRef.current;
    if (!p) return;
    try {
      showResult(swingFromVideo(p.video, p.track, w, p.ctx));
    } catch (err) {
      setView({ kind: "error", message: describe(err) });
    }
  };

  switch (view.kind) {
    case "pick-source":
      return <SwingSourcePicker onSample={onSample} onFile={onFile} onCamera={() => setView({ kind: "camera" })} />;
    case "camera":
      return <SwingCamera onCaptured={showResult} onCancel={reset} />;
    case "result":
      return view.result.origin === "camera" ? (
        <SwingResultView result={view.result} againLabel="Swing again" onAgain={() => setView({ kind: "camera" })} />
      ) : (
        <SwingResultView result={view.result} againLabel="New clip" onAgain={reset} />
      );
    case "working": {
      const pct = view.total ? (100 * view.done) / view.total : 0;
      return (
        <section aria-labelledby="working-title" className="mx-auto max-w-[960px] px-4 pt-5 sm:px-6">
          <div className="flex flex-wrap items-baseline gap-3">
            <h1 id="working-title" className="text-[20px] font-semibold [font-stretch:110%]">
              {view.title}
            </h1>
            <button type="button" onClick={reset} className="ml-auto rounded-sm border border-line px-3 py-1.5 text-[13px] hover:border-muted">
              Cancel
            </button>
          </div>
          <div className="relative mt-4 aspect-video max-h-[64vh] w-full overflow-hidden rounded-md bg-black">
            <canvas ref={previewRef} className="absolute inset-0 h-full w-full" role="img" aria-label="Frame being analysed" />
          </div>
          <div className="mt-3 h-1 w-full overflow-hidden rounded-full bg-panel" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)} aria-label="Analysis progress">
            <div className="h-full bg-signal" style={{ width: `${pct}%` }} />
          </div>
          <p className="num mt-2 text-[13px] text-muted" role="status">
            {view.step}
            {view.total > 0 && (
              <span className="ml-2 text-ink">
                {view.done} / {view.total}
              </span>
            )}
            {view.backend && <span className="ml-3">{view.backend}</span>}
          </p>
        </section>
      );
    }
    case "choose-swing":
      return (
        <section aria-labelledby="choose-title" className="mx-auto max-w-[720px] px-4 pt-8 sm:px-6">
          <h1 id="choose-title" className="text-[20px] font-semibold [font-stretch:110%]">
            {view.windows.length} swings in {view.title}
          </h1>
          <p className="mt-1 text-muted">Pick the one to analyse. The fastest is marked.</p>
          <ul className="mt-5 divide-y divide-line rounded-md border border-line bg-panel">
            {view.windows.map((w, i) => (
              <li key={w.start}>
                <button type="button" onClick={() => chooseSwing(w)} className="flex w-full items-baseline gap-4 px-4 py-3 text-left hover:bg-raised">
                  <span className="num w-20">Swing {i + 1}</span>
                  <span className="num text-muted">at {(w.address / view.fps).toFixed(1)} s</span>
                  <span className="num ml-auto text-muted">peak hand speed {w.peakSpeed.toFixed(1)} torso lengths/s</span>
                  {i === view.best && <span className="text-[12px] text-ink">fastest</span>}
                </button>
              </li>
            ))}
          </ul>
        </section>
      );
    case "error":
      return (
        <section role="alert" className="mx-auto max-w-[720px] px-4 pt-8 sm:px-6">
          <h1 className="text-[20px] font-semibold [font-stretch:110%]">The clip could not be analysed</h1>
          <p className="mt-2 text-muted">{view.message}</p>
          <button type="button" onClick={reset} className="mt-5 rounded-sm bg-ink px-4 py-2 text-[14px] font-medium text-canvas hover:bg-white">
            Choose another clip
          </button>
        </section>
      );
  }
}
