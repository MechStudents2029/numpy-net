// The TypeScript forward pass must reproduce NumPy's outputs on the exported
// weights. samples.json holds MNIST test digits with every layer's output
// computed by numpy_net (examples/export_web.py).
import { describe, expect, it } from "vitest";
import { decodeFloat32, forwardAll, loadNet, predict, softmax } from "../src/net.ts";
import { model, samples, toInput } from "./fixtures.ts";

const net = loadNet(model);
const maxAbsDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  expect(a.length).toBe(b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
  return m;
};

describe("JS forward pass vs NumPy", () => {
  it("has the exported architecture", () => {
    expect(net.layers.map((l) => l.type)).toEqual(["dense", "relu", "dense"]);
    expect(samples.length).toBeGreaterThanOrEqual(10);
  });

  it("matches NumPy logits, probabilities and hidden activations on every saved sample", () => {
    let worstLogit = 0, worstHidden = 0, worstProb = 0;
    for (const s of samples) {
      const p = predict(net, toInput(s));
      worstLogit = Math.max(worstLogit, maxAbsDiff(p.logits, s.logits));
      worstProb = Math.max(worstProb, maxAbsDiff(p.probs, s.probs));
      worstHidden = Math.max(worstHidden, maxAbsDiff(p.hidden[0]!, s.hidden[0]!));
      expect(p.pred).toBe(s.pred);
    }
    // Both sides use the same float32 weights accumulated in float64; only the
    // summation order differs, so differences are at rounding level.
    expect(worstLogit).toBeLessThan(1e-9);
    expect(worstHidden).toBeLessThan(1e-9);
    expect(worstProb).toBeLessThan(1e-9);
  });

  it("returns one output per layer", () => {
    const outs = forwardAll(net, toInput(samples[0]!));
    expect(outs.map((o) => o.length)).toEqual([128, 128, 10]);
  });
});

describe("helpers", () => {
  it("decodes little-endian float32 base64", () => {
    // 1.0f = 0x3f800000 -> bytes 00 00 80 3f (same string the Python test checks).
    expect(Array.from(decodeFloat32("AACAPwAAAAA=", 2))).toEqual([1, 0]);
    expect(() => decodeFloat32("AACAPw==", 2)).toThrow();
  });

  it("softmax is stable for huge logits and sums to 1", () => {
    const p = softmax([1000, 1001, 999]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(p[1]).toBeGreaterThan(p[0]!);
    expect(Number.isFinite(p[0]!)).toBe(true);
  });

  it("rejects an unknown format", () => {
    expect(() => loadNet({ ...model, format: "other" })).toThrow();
  });
});
