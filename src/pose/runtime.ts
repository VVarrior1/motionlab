/**
 * MediaPipe Pose Landmarker in the browser: one place that loads the WASM runtime and the model,
 * picks the GPU delegate when it works, and turns results into engine PoseFrames.
 *
 * Browser only. The tasks-vision bundle is imported dynamically so it never runs during
 * server rendering and is not downloaded until a page needs pose.
 */
import type { PoseLandmarker } from "@mediapipe/tasks-vision";
import type { PoseFrame } from "../engine/types";
import { toPoseFrame } from "./toPoseFrame";

export type Backend = "GPU" | "CPU";

/** Self-hosted so the app works offline after the first load and never calls a third-party CDN. */
const WASM_BASE = "/mediapipe";
const MODEL_URL = "/models/pose_landmarker_full.task";
/** Gap inserted when a caller's timestamps go backwards (about one 30 fps frame). */
const RESTART_GAP_MS = 33;

export interface PoseRuntime {
  readonly backend: Backend;
  /**
   * Run the model on the current image of `source`. `tMs` becomes the frame's timestamp; MediaPipe
   * requires timestamps to increase strictly within one runtime, so if `tMs` goes backwards the
   * model is given a shifted clock from then on (the returned frame always keeps `tMs`).
   */
  detect(source: HTMLVideoElement | HTMLCanvasElement | ImageBitmap, tMs: number): { frame: PoseFrame; ms: number };
  close(): void;
}

type Vision = typeof import("@mediapipe/tasks-vision");

let visionPromise: Promise<Vision> | null = null;
let filesetPromise: Promise<Awaited<ReturnType<Vision["FilesetResolver"]["forVisionTasks"]>>> | null = null;
let modelPromise: Promise<Uint8Array> | null = null;
/** Set once the GPU delegate has failed on this page, so later runtimes go straight to CPU. */
let gpuFailed = false;

function loadVision(): Promise<Vision> {
  visionPromise ??= import("@mediapipe/tasks-vision");
  return visionPromise;
}

async function loadFileset() {
  const { FilesetResolver } = await loadVision();
  filesetPromise ??= FilesetResolver.forVisionTasks(WASM_BASE);
  return filesetPromise;
}

function loadModel(): Promise<Uint8Array> {
  modelPromise ??= fetch(MODEL_URL)
    .then(async (res) => {
      if (!res.ok) throw new Error(`Could not load the pose model (HTTP ${res.status}).`);
      return new Uint8Array(await res.arrayBuffer());
    })
    .catch((err: unknown) => {
      // Forget the failure so the next attempt downloads again instead of replaying the error.
      modelPromise = null;
      throw err;
    });
  return modelPromise;
}

async function createLandmarker(delegate: Backend): Promise<PoseLandmarker> {
  const [{ PoseLandmarker }, fileset, model] = await Promise.all([loadVision(), loadFileset(), loadModel()]);
  return PoseLandmarker.createFromOptions(fileset, {
    // A copy, because the runtime may take ownership of the buffer it is given.
    baseOptions: { modelAssetBuffer: model.slice(), delegate },
    runningMode: "VIDEO",
    numPoses: 1,
  });
}

/** Run one inference on a blank image: GPU delegates can construct fine and still fail on first use. */
function warmUp(landmarker: PoseLandmarker): void {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  canvas.getContext("2d")?.fillRect(0, 0, 64, 64);
  landmarker.detectForVideo(canvas, 0);
}

/**
 * A fresh landmarker. Each runtime keeps its own tracking state, so analysing a file in a new
 * runtime gives the same result every time regardless of what ran before it.
 */
export async function createPoseRuntime(): Promise<PoseRuntime> {
  let backend: Backend = "CPU";
  let landmarker: PoseLandmarker | null = null;
  if (!gpuFailed) {
    try {
      landmarker = await createLandmarker("GPU");
      warmUp(landmarker);
      backend = "GPU";
    } catch {
      landmarker?.close();
      landmarker = null;
      gpuFailed = true;
    }
  }
  if (!landmarker) {
    landmarker = await createLandmarker("CPU");
    warmUp(landmarker);
  }
  const lm = landmarker;
  // The warm-up used timestamp 0.
  let lastTs = 0;
  // When a caller's clock restarts (a new clip on the same runtime), its times are shifted past the
  // last one rather than squeezed together: MediaPipe's landmark smoothing reads the spacing.
  let shift = 0;
  return {
    backend,
    detect(source, tMs) {
      if (tMs + shift <= lastTs) shift = lastTs - tMs + RESTART_GAP_MS;
      const ts = tMs + shift;
      lastTs = ts;
      const t0 = performance.now();
      const result = lm.detectForVideo(source, ts);
      const ms = performance.now() - t0;
      return { frame: toPoseFrame(result, tMs), ms };
    },
    close() {
      lm.close();
    },
  };
}

/** Start downloading the runtime and model early (for example when a page mounts). */
export function preloadPose(): void {
  void loadFileset().catch(() => undefined);
  void loadModel().catch(() => undefined);
}
