/**
 * Turning per-frame event scores into eight event frames.
 *
 * Inputs are per-event log-probabilities over time (each event row is a log-softmax over the
 * clip's frames), laid out [event][T].
 */

/** Log-softmax over time for each event row of logits laid out [event][T]. */
export function logSoftmaxOverTime(logits: Float32Array, events: number, T: number): Float64Array {
  const out = new Float64Array(events * T);
  for (let e = 0; e < events; e++) {
    const o = e * T;
    let max = -Infinity;
    for (let t = 0; t < T; t++) max = Math.max(max, logits[o + t]);
    let sum = 0;
    for (let t = 0; t < T; t++) sum += Math.exp(logits[o + t] - max);
    const lse = max + Math.log(sum);
    for (let t = 0; t < T; t++) out[o + t] = logits[o + t] - lse;
  }
  return out;
}

/**
 * GolfDB's official decoder: each event independently takes the frame with its highest score.
 * Nothing stops two events from swapping order.
 */
export function decodeArgmax(logp: Float64Array, events: number, T: number): number[] {
  const frames: number[] = [];
  for (let e = 0; e < events; e++) {
    let best = 0;
    for (let t = 1; t < T; t++) if (logp[e * T + t] > logp[e * T + best]) best = t;
    frames.push(best);
  }
  return frames;
}

/**
 * Most likely event frames given that events happen in order: maximises
 * sum_e logp[e][t_e] subject to t_{e+1} >= t_e + minGap. Viterbi with a running prefix
 * maximum, O(events * T). Falls back to argmax when the clip is too short to fit the order.
 */
export function decodeOrdered(logp: Float64Array, events: number, T: number, minGap = 1): number[] {
  if (T < 1 + (events - 1) * minGap) return decodeArgmax(logp, events, T);
  let score = Float64Array.from(logp.subarray(0, T));
  const back = new Int32Array(events * T);
  for (let e = 1; e < events; e++) {
    const next = new Float64Array(T);
    let run = -Infinity;
    let arg = 0;
    for (let t = 0; t < T; t++) {
      const s = t - minGap;
      if (s >= 0 && score[s] > run) {
        run = score[s];
        arg = s;
      }
      next[t] = run + logp[e * T + t];
      back[e * T + t] = arg;
    }
    score = next;
  }
  let t = 0;
  for (let i = 1; i < T; i++) if (score[i] > score[t]) t = i;
  const frames = new Array<number>(events);
  for (let e = events - 1; e >= 0; e--) {
    frames[e] = t;
    t = back[e * T + t];
  }
  return frames;
}
