"use client";

import { useEffect, useRef, useState } from "react";
import { assessFrame, PoseSmoother, SwingAutoCapture, type PoseFrame } from "@/engine";
import { countCameras, defaultFacing, openCamera, playStream, stopCamera, type Facing } from "@/pose/camera";
import { FramesClipSource } from "@/pose/clipSource";
import { FrameRing } from "@/pose/frameRing";
import { startLiveFeed } from "@/pose/liveFeed";
import { createPoseRuntime, type Backend } from "@/pose/runtime";
import { paintLive } from "@/lib/draw";
import { swingFromCapture, type SwingResult } from "@/lib/swingSession";
import { LiveReadout } from "@/components/live/LiveReadout";

interface Props {
  onCaptured: (result: SwingResult) => void;
  onCancel: () => void;
}

type Status =
  | { kind: "starting" }
  | { kind: "live"; message: string; ready: boolean; armed: boolean }
  | { kind: "error"; message: string };

/** Readouts are refreshed at most this often; the canvas itself redraws on every analysed frame. */
const READOUT_INTERVAL_MS = 250;

/** Live camera with automatic swing capture. */
export function SwingCamera({ onCaptured, onCancel }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [facing, setFacing] = useState<Facing>(defaultFacing);
  const [cameras, setCameras] = useState(0);
  const [status, setStatus] = useState<Status>({ kind: "starting" });
  const [stats, setStats] = useState<{ ms: number | null; fps: number | null; backend: Backend | null }>({
    ms: null,
    fps: null,
    backend: null,
  });
  const onCapturedRef = useRef(onCaptured);
  useEffect(() => {
    onCapturedRef.current = onCaptured;
  }, [onCaptured]);

  useEffect(() => {
    let cancelled = false;
    let stopFeed: (() => void) | null = null;
    let stream: MediaStream | null = null;
    let runtimeClose: (() => void) | null = null;
    const ring = new FrameRing(6000);
    const video = document.createElement("video");

    (async () => {
      try {
        const [cam, runtime] = await Promise.all([openCamera(facing), createPoseRuntime()]);
        if (cancelled) {
          // Unmounted while starting: the cleanup already ran, so release these here.
          stopCamera(cam.stream);
          runtime.close();
          return;
        }
        stream = cam.stream;
        runtimeClose = () => runtime.close();
        await playStream(video, cam.stream);
        setCameras(await countCameras());
        const w = video.videoWidth;
        const h = video.videoHeight;
        const capture = new SwingAutoCapture(w, h);
        // Display-only smoothing so the preview skeleton does not jitter; capture gets raw frames
        // because analyzeSwing smooths them itself (zero-phase, which a live filter cannot be).
        const display = new PoseSmoother({}, w / h);
        let lastReadout = 0;
        let lastMessage = "";
        setStats((s) => ({ ...s, backend: runtime.backend }));

        const report = (frame: PoseFrame, now: number, ms: number, fps: number | null) => {
          const q = assessFrame(frame);
          const armed = capture.isArmed;
          const message = armed
            ? "Swing seen. Hold your finish."
            : !frame.ok
              ? "No one in view. Step into the frame."
              : (q.hint ?? "Ready. Swing when you like.");
          if (message !== lastMessage) {
            lastMessage = message;
            setStatus({ kind: "live", message, ready: q.ok && frame.ok, armed });
          }
          if (now - lastReadout > READOUT_INTERVAL_MS) {
            lastReadout = now;
            setStats({ ms, fps, backend: runtime.backend });
          }
        };

        stopFeed = startLiveFeed(
          video,
          runtime,
          ({ frame, inferenceMs, fps }) => {
            const canvas = canvasRef.current;
            if (canvas) paintLive(canvas, video, display.push(frame), cam.mirror);
            void ring.push(video, frame.t);
            report(frame, performance.now(), inferenceMs, fps);
            const captured = capture.push(frame);
            if (!captured) return;
            stopFeed?.();
            const times = captured.track.frames.map((f) => f.t);
            const source = new FramesClipSource(ring.take(times), times, w, h);
            try {
              onCapturedRef.current(
                swingFromCapture(captured.track, source, {
                  title: "Camera swing",
                  origin: "camera",
                  backend: runtime.backend,
                  fpsMeasured: true,
                  knownSlowMotion: false,
                }),
              );
            } catch (err) {
              source.dispose();
              setStatus({ kind: "error", message: `The swing could not be analysed: ${err instanceof Error ? err.message : String(err)}` });
            }
          },
          { clock: "wall" },
        );
      } catch (err) {
        if (!cancelled) setStatus({ kind: "error", message: err instanceof Error ? err.message : String(err) });
      }
    })();

    return () => {
      cancelled = true;
      stopFeed?.();
      stopCamera(stream);
      runtimeClose?.();
      ring.clear();
      video.srcObject = null;
    };
  }, [facing]);

  const live = status.kind === "live" ? status : null;
  return (
    <section aria-labelledby="camera-title" className="mx-auto max-w-[960px] px-4 pt-5 sm:px-6">
      <div className="flex flex-wrap items-center gap-3">
        <h1 id="camera-title" className="text-[20px] font-semibold [font-stretch:110%]">
          Camera
        </h1>
        <LiveReadout inferenceMs={stats.ms} fps={stats.fps} backend={stats.backend} />
        <div className="ml-auto flex gap-2">
          {cameras > 1 && (
            <button
              type="button"
              onClick={() => setFacing((f) => (f === "user" ? "environment" : "user"))}
              className="rounded-sm border border-line bg-raised px-3 py-1.5 text-[13px] hover:border-muted"
            >
              Flip camera
            </button>
          )}
          <button type="button" onClick={onCancel} className="rounded-sm border border-line px-3 py-1.5 text-[13px] hover:border-muted">
            Stop
          </button>
        </div>
      </div>
      <div className="relative mt-4 aspect-video max-h-[70vh] w-full overflow-hidden rounded-md bg-black">
        <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" aria-label="Camera preview with the detected skeleton" role="img" />
      </div>
      <p
        role="status"
        className={`mt-3 border-l-2 pl-3 text-[15px] ${
          status.kind === "error" ? "border-warn text-warn" : live?.armed || live?.ready ? "border-signal" : "border-line text-muted"
        }`}
      >
        {status.kind === "starting" && "Starting the camera and the pose model…"}
        {status.kind === "error" && status.message}
        {live?.message}
      </p>
      <p className="mt-2 text-[13px] text-faint">
        Prop the phone at hip height, face-on or down the line, far enough back that your hands stay in frame at the top.
        Each swing is cut out on its own about 1.5 s after the finish.
      </p>
    </section>
  );
}
