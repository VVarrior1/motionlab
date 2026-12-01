/**
 * Forward pass of SwingEventNet (ml/model.py) in plain TypeScript.
 *
 * Network: 1x1 conv (input projection) -> ReLU -> N residual blocks
 * [x + ReLU(dilated conv k=3 (x))] -> 1x1 conv to 8 event logits per frame.
 * BatchNorm is folded into each conv's weights by ml/export.py, so inference is convs only.
 * Activations are frame-major (T x C), the same layout as the feature matrix.
 */

/** Weights as written by ml/export.py. Tensors are base64 little-endian float16 or float32. */
export interface SerializedWeights {
  format: "motionlab-swing-tcn-v1";
  dtype: "float16" | "float32";
  numFeatures: number;
  numEvents: number;
  channels: number;
  input: { w: string; b: string };
  blocks: { dilation: number; w: string; b: string }[];
  head: { w: string; b: string };
}

interface Layer {
  /** Weights laid out [out][tap][in] (ml/export.py transposes torch's [out][in][tap]). */
  w: Float32Array;
  b: Float32Array;
  inCh: number;
  outCh: number;
  kernel: number;
  dilation: number;
}

export interface Net {
  numFeatures: number;
  numEvents: number;
  input: Layer;
  blocks: Layer[];
  head: Layer;
}

function base64Bytes(s: string): Uint8Array {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** IEEE 754 half -> single precision. */
function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * frac * 2 ** -24;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

function decodeTensor(s: string, dtype: SerializedWeights["dtype"], expected: number): Float32Array {
  const bytes = base64Bytes(s);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const size = dtype === "float16" ? 2 : 4;
  if (bytes.byteLength !== expected * size) {
    throw new Error(`weights: expected ${expected} values, got ${bytes.byteLength / size}`);
  }
  const out = new Float32Array(expected);
  for (let i = 0; i < expected; i++) {
    out[i] = size === 2 ? halfToFloat(view.getUint16(2 * i, true)) : view.getFloat32(4 * i, true);
  }
  return out;
}

export function loadNet(sw: SerializedWeights): Net {
  if (sw.format !== "motionlab-swing-tcn-v1") throw new Error(`unknown weights format ${sw.format}`);
  const C = sw.channels;
  const layer = (t: { w: string; b: string }, inCh: number, outCh: number, kernel: number, dilation: number): Layer => ({
    w: decodeTensor(t.w, sw.dtype, outCh * inCh * kernel),
    b: decodeTensor(t.b, sw.dtype, outCh),
    inCh,
    outCh,
    kernel,
    dilation,
  });
  return {
    numFeatures: sw.numFeatures,
    numEvents: sw.numEvents,
    input: layer(sw.input, sw.numFeatures, C, 1, 1),
    blocks: sw.blocks.map((b) => layer(b, C, C, 3, b.dilation)),
    head: layer(sw.head, C, sw.numEvents, 1, 1),
  };
}

/**
 * 1D convolution with zero padding that keeps length T ("same"), matching
 * torch.nn.Conv1d(padding=dilation * (kernel - 1) / 2).
 *
 * x and the result are frame-major ([T][channel]) and `w` is stored [out][tap][in], so the
 * inner loop is a dot product over contiguous memory. Four output channels are computed per
 * pass so each input value is loaded once for four multiply-adds; this is what keeps a
 * 300-frame clip in the low milliseconds without SIMD or WebAssembly.
 */
function conv(layer: Layer, x: Float32Array, T: number, relu: boolean): Float32Array {
  const { w, b, inCh, outCh, kernel, dilation } = layer;
  const out = new Float32Array(T * outCh);
  const half = (kernel - 1) >> 1;
  const rowLen = kernel * inCh;
  for (let t = 0; t < T; t++) {
    for (let o = 0; o < outCh; o += 4) {
      const n = Math.min(4, outCh - o);
      let a0 = b[o];
      let a1 = n > 1 ? b[o + 1] : 0;
      let a2 = n > 2 ? b[o + 2] : 0;
      let a3 = n > 3 ? b[o + 3] : 0;
      const w0 = o * rowLen;
      const w1 = n > 1 ? w0 + rowLen : w0;
      const w2 = n > 2 ? w0 + 2 * rowLen : w0;
      const w3 = n > 3 ? w0 + 3 * rowLen : w0;
      for (let k = 0; k < kernel; k++) {
        const src = t + (k - half) * dilation;
        if (src < 0 || src >= T) continue; // tap falls in the zero padding
        const xb = src * inCh;
        const wk = k * inCh;
        for (let i = 0; i < inCh; i++) {
          const xi = x[xb + i];
          a0 += w[w0 + wk + i] * xi;
          a1 += w[w1 + wk + i] * xi;
          a2 += w[w2 + wk + i] * xi;
          a3 += w[w3 + wk + i] * xi;
        }
      }
      const ob = t * outCh + o;
      out[ob] = relu && a0 < 0 ? 0 : a0;
      if (n > 1) out[ob + 1] = relu && a1 < 0 ? 0 : a1;
      if (n > 2) out[ob + 2] = relu && a2 < 0 ? 0 : a2;
      if (n > 3) out[ob + 3] = relu && a3 < 0 ? 0 : a3;
    }
  }
  return out;
}

/**
 * features: frame-major (T x numFeatures). Returns logits as [event][T]: logits[e * T + t].
 */
export function forward(net: Net, features: Float32Array, T: number): Float32Array {
  const F = net.numFeatures;
  if (features.length !== T * F) throw new Error(`features: expected ${T * F} values, got ${features.length}`);
  let h = conv(net.input, features, T, true);
  for (const block of net.blocks) {
    const r = conv(block, h, T, true);
    for (let i = 0; i < h.length; i++) r[i] += h[i];
    h = r;
  }
  const y = conv(net.head, h, T, false);
  // Frame-major -> [event][T] for the decoders.
  const E = net.numEvents;
  const logits = new Float32Array(E * T);
  for (let t = 0; t < T; t++) for (let e = 0; e < E; e++) logits[e * T + t] = y[t * E + e];
  return logits;
}
