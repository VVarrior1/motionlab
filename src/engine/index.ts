/** Public API of the motion engine. Pure TypeScript: runs in the browser, a worker and Node. */
export * from "./types";
export * from "./geometry";
export {
  OneEuroFilter, PoseSmoother, smoothTrack, DEFAULT_SMOOTHER_OPTIONS,
  type OneEuroParams, type PoseSmootherOptions,
} from "./filters/oneEuro";
export {
  assessFrame, assessTrack, FULL_BODY, DEFAULT_QUALITY_OPTIONS,
  type BodyRegion, type FrameQuality, type QualityOptions, type TrackQuality,
} from "./quality";

export { analyzeSwing, type AnalyzeOptions, type EventSource, type SwingAnalysis, type SwingSeries } from "./swing/analyze";
export { heuristicEvents, DEFAULT_HEURISTIC_OPTIONS, type HeuristicOptions } from "./swing/heuristic";
export {
  findSwingWindows, sliceTrack, SwingAutoCapture, DEFAULT_WINDOW_OPTIONS, DEFAULT_AUTO_CAPTURE_OPTIONS,
  type AutoCaptureOptions, type CapturedSwing, type SwingWindow, type SwingWindowOptions,
} from "./swing/window";
export { classifyView, type CameraView, type Handedness, type ViewEstimate } from "./swing/view";
export {
  computeMetrics, computeTempo, formatMetricValue, referenceFor, METRIC_DEFINITIONS, REFERENCE_SOURCE,
  type KnownView, type MetricId, type MetricUnit, type ReferenceRange, type SwingMetric, type Tempo,
} from "./swing/metrics";
export { computeSwingSignals, type SwingSignals } from "./swing/signals";

export {
  MOVEMENTS, MOVEMENT_LIST, SIDES,
  type AngleSpec, type Movement, type MovementId, type NormativeRange, type RepThresholds, type Side, type TrunkLeanCheck,
} from "./range/movements";
export { measureAngle, trunkLean } from "./range/measure";
export { RepCounter, type Rep, type RepPhase } from "./range/repCounter";
export {
  RangeSession, type CompensationFlag, type RangeSummary, type RangeUpdate, type SessionRep, type SideSummary,
} from "./range/session";
