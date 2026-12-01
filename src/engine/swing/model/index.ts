import type { PoseTrack, SwingEvents } from "../../types";
import { SWING_EVENTS } from "../../types";
import { decodeOrdered, logSoftmaxOverTime } from "./decode";
import { computeFeatures } from "./features";
import { forward, loadNet, type SerializedWeights } from "./net";
import weights from "./weights.json";

/**
 * Swing event model: a pose sequence in, the eight GolfDB events out.
 * Trained by ml/train.py on GolfDB poses; benchmark numbers in ml/results.json.
 */

export interface SwingModel {
  predictEvents(track: PoseTrack): SwingEvents;
  eventProbabilities(track: PoseTrack): Float32Array[];
}

/** A model from any exported weights file (the benchmark script loads per-fold weights). */
export function createSwingModel(serialized: SerializedWeights): SwingModel {
  const net = loadNet(serialized);

  /** Per-event log-probabilities over time, laid out [event][T]. */
  const logProbs = (track: PoseTrack): Float64Array => {
    const feats = computeFeatures(track);
    const logits = forward(net, feats.data, feats.frames);
    return logSoftmaxOverTime(logits, net.numEvents, feats.frames);
  };

  return {
    predictEvents(track) {
      const T = track.frames.length;
      if (T === 0) throw new Error("predictEvents: the track has no frames");
      const logp = logProbs(track);
      // Joint, order-constrained decoding: the events of one swing cannot swap places.
      const frames = decodeOrdered(logp, net.numEvents, T);
      return { frames, confidence: frames.map((t, e) => Math.exp(logp[e * T + t])) };
    },
    eventProbabilities(track) {
      const T = track.frames.length;
      if (T === 0) return SWING_EVENTS.map(() => new Float32Array(0));
      const logp = logProbs(track);
      return SWING_EVENTS.map((_, e) => Float32Array.from(logp.subarray(e * T, (e + 1) * T), (v) => Math.exp(v)));
    },
  };
}

let shipped: SwingModel | null = null;
function shippedModel(): SwingModel {
  shipped ??= createSwingModel(weights as SerializedWeights);
  return shipped;
}

/**
 * Locate the eight swing events in a pose track that contains ONE swing (roughly: a second
 * or two before address to the finish). `confidence` is the model's probability at each
 * chosen frame.
 */
export function predictEvents(track: PoseTrack): SwingEvents {
  return shippedModel().predictEvents(track);
}

/**
 * For each of the eight events (SWING_EVENTS order), the probability that it happens at each
 * frame of the track: one value per frame, summing to 1 over the track. For the UI timeline.
 */
export function eventProbabilities(track: PoseTrack): Float32Array[] {
  return shippedModel().eventProbabilities(track);
}
