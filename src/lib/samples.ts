/** The licensed sample clips in public/samples, typed. */
import type { CameraView, MovementId } from "@/engine";
import manifest from "../../public/samples/samples.json";

export interface SampleClip {
  id: string;
  /** URL of the video, served from /samples. */
  src: string;
  poster: string;
  program: "swing" | "range";
  view: Exclude<CameraView, "unknown"> | "front" | "side-on";
  movement?: MovementId;
  fps: number;
  durationS: number;
  /** True when the clip is slowed-down footage, so seconds are not real time. */
  slowMotion: boolean;
  credit: string;
}

interface ManifestEntry {
  id: string;
  file: string;
  poster: string;
  program: string;
  view: string;
  movement?: string;
  fps: number;
  durationS: number;
  slowMotion: boolean;
  credit: string;
}

const SAMPLES: SampleClip[] = (manifest as ManifestEntry[]).map((e) => ({
  ...e,
  src: `/samples/${e.file}`,
  poster: `/samples/${e.poster}`,
  program: e.program as SampleClip["program"],
  view: e.view as SampleClip["view"],
  movement: e.movement as MovementId | undefined,
}));

export const SWING_SAMPLES = SAMPLES.filter((s) => s.program === "swing");
export const RANGE_SAMPLES = SAMPLES.filter((s) => s.program === "range");

const VIEW_NAMES: Record<SampleClip["view"], string> = {
  "face-on": "Face-on",
  "down-the-line": "Down the line",
  front: "Front",
  "side-on": "Side-on",
};

export function viewName(view: SampleClip["view"]): string {
  return VIEW_NAMES[view];
}
