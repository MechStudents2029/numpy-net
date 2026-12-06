// Forward pass of a numpy-net model exported by numpy_net/export.py
// (format "numpy-net/v1"): float32 weights, base64, W row-major (in, out).
// Plain loops, no dependencies. Accumulates in float64 like NumPy does when it
// runs the float32 weights upcast to float64, so outputs match to ~1e-12.

export type LayerSpec =
  | { type: "dense"; in: number; out: number; W: string; b: string }
  | { type: "relu" | "sigmoid" | "tanh" };

export interface ExportedModel {
  format: string;
  dtype: string;
  byteorder: string;
  layers: LayerSpec[];
  meta: Record<string, unknown>;
}

export type Layer =
  | { type: "dense"; in: number; out: number; W: Float32Array; b: Float32Array }
  | { type: "relu" | "sigmoid" | "tanh" };

export interface Net {
  layers: Layer[];
  meta: Record<string, unknown>;
}

/** base64 -> Float32Array, reading little-endian regardless of host order. */
export function decodeFloat32(b64: string, expected: number): Float32Array {
  const bin = atob(b64);
  if (bin.length !== expected * 4) {
    throw new Error(`expected ${expected} float32 values, got ${bin.length / 4}`);
  }
  const view = new DataView(new ArrayBuffer(bin.length));
  for (let i = 0; i < bin.length; i++) view.setUint8(i, bin.charCodeAt(i));
  const out = new Float32Array(expected);
  for (let i = 0; i < expected; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}

export function loadNet(model: ExportedModel): Net {
  if (model.format !== "numpy-net/v1") throw new Error(`unsupported format ${model.format}`);
  const layers: Layer[] = model.layers.map((spec) => {
    if (spec.type === "dense") {
      return {
        type: "dense",
        in: spec.in,
        out: spec.out,
        W: decodeFloat32(spec.W, spec.in * spec.out),
        b: decodeFloat32(spec.b, spec.out),
      };
    }
    if (spec.type === "relu" || spec.type === "sigmoid" || spec.type === "tanh") return { type: spec.type };
    throw new Error(`unknown layer type ${(spec as { type: string }).type}`);
  });
  return { layers, meta: model.meta };
}

/** y = x W + b. Loops over inputs in the outer loop so W is read row by row,
 * and skips zero inputs (most pixels of a digit are background). */
export function dense(x: ArrayLike<number>, W: Float32Array, b: Float32Array, nIn: number, nOut: number): Float64Array {
  if (x.length !== nIn) throw new Error(`dense: expected ${nIn} inputs, got ${x.length}`);
  const y = new Float64Array(nOut);
  for (let j = 0; j < nOut; j++) y[j] = b[j]!;
  for (let i = 0; i < nIn; i++) {
    const xi = x[i]!;
    if (xi === 0) continue;
    const row = i * nOut;
    for (let j = 0; j < nOut; j++) y[j]! += xi * W[row + j]!;
  }
  return y;
}

function activate(type: "relu" | "sigmoid" | "tanh", x: Float64Array): Float64Array {
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = x[i]!;
    y[i] = type === "relu" ? (v > 0 ? v : 0) : type === "tanh" ? Math.tanh(v) : 1 / (1 + Math.exp(-v));
  }
  return y;
}

/** Output of every layer (same list numpy_net.export.activations returns). */
export function forwardAll(net: Net, x: ArrayLike<number>): Float64Array[] {
  const outs: Float64Array[] = [];
  let h: ArrayLike<number> = x;
  for (const layer of net.layers) {
    const out = layer.type === "dense" ? dense(h, layer.W, layer.b, layer.in, layer.out) : activate(layer.type, h as Float64Array);
    outs.push(out);
    h = out;
  }
  return outs;
}

/** Numerically stable softmax (subtract the max logit first). */
export function softmax(logits: ArrayLike<number>): Float64Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]!);
  const p = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += p[i] = Math.exp(logits[i]! - max);
  for (let i = 0; i < p.length; i++) p[i]! /= sum;
  return p;
}

export interface Prediction {
  logits: Float64Array;
  probs: Float64Array;
  hidden: Float64Array[]; // post-activation outputs of each hidden layer
  pred: number;
}

export function predict(net: Net, x: ArrayLike<number>): Prediction {
  const outs = forwardAll(net, x);
  const logits = outs[outs.length - 1]!;
  const hidden = outs.filter((_, i) => net.layers[i]!.type !== "dense" && i < outs.length - 1);
  const probs = softmax(logits);
  let pred = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i]! > logits[pred]!) pred = i;
  return { logits, probs, hidden, pred };
}

/** Weights feeding hidden unit `unit` of the first dense layer, as a 784-vector
 * (what that unit "looks for" in the 28x28 input). */
export function inputWeights(net: Net, unit: number): Float32Array {
  const first = net.layers[0];
  if (!first || first.type !== "dense") throw new Error("first layer is not dense");
  const w = new Float32Array(first.in);
  for (let i = 0; i < first.in; i++) w[i] = first.W[i * first.out + unit]!;
  return w;
}
