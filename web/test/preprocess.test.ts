import { describe, expect, it } from "vitest";
import { loadNet, predict } from "../src/net.ts";
import { boundingBox, centerOfMass, resampleArea, toMNIST, type Gray } from "../src/preprocess.ts";
import { model, samples, toInput } from "./fixtures.ts";

function blank(w: number, h: number): Gray {
  return { width: w, height: h, data: new Float64Array(w * h) };
}

function rect(img: Gray, x0: number, y0: number, x1: number, y1: number) {
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) img.data[y * img.width + x] = 1;
}

/** Nearest-neighbour upscale of a 28x28 MNIST digit by `k`, pasted at (ox, oy)
 * on a bigger canvas: what the demo sees if you "drew" exactly that digit. */
function upscale(pixels: number[], k: number, canvas: number, ox: number, oy: number): Gray {
  const img = blank(canvas, canvas);
  for (let y = 0; y < 28 * k; y++)
    for (let x = 0; x < 28 * k; x++)
      img.data[(y + oy) * canvas + x + ox] = pixels[Math.floor(y / k) * 28 + Math.floor(x / k)]! / 255;
  return img;
}

describe("MNIST-style preprocessing", () => {
  it("returns zeros for an empty canvas", () => {
    expect(toMNIST(blank(280, 280)).every((v) => v === 0)).toBe(true);
  });

  it("finds a half-open bounding box", () => {
    const img = blank(50, 40);
    rect(img, 10, 5, 20, 30);
    expect(boundingBox(img)).toEqual({ x0: 10, y0: 5, x1: 20, y1: 30 });
  });

  it("area resampling preserves mean intensity", () => {
    const img = blank(40, 40);
    rect(img, 0, 0, 20, 40); // left half on
    const small = resampleArea(img, 0, 0, 40, 40, 7, 7);
    const mean = small.reduce((a, b) => a + b, 0) / small.length;
    expect(mean).toBeCloseTo(0.5, 10);
  });

  it("scales the longer side to 20 px, keeps aspect ratio, centres mass at (14, 14)", () => {
    const img = blank(280, 280);
    rect(img, 30, 40, 80, 240); // tall bar in the top-left: 50 x 200
    const x = toMNIST(img);
    const g = { width: 28, height: 28, data: x };
    const bb = boundingBox(g)!;
    expect(bb.y1 - bb.y0).toBe(20);
    expect(bb.x1 - bb.x0).toBe(5);
    const { cx, cy } = centerOfMass(x, 28, 28);
    expect(Math.abs(cx - 14)).toBeLessThanOrEqual(0.5);
    expect(Math.abs(cy - 14)).toBeLessThanOrEqual(0.5);
    expect(Math.max(...x)).toBeLessThanOrEqual(1);
  });

  it("is translation invariant", () => {
    const a = blank(280, 280), b = blank(280, 280);
    rect(a, 20, 20, 120, 60);
    rect(b, 150, 200, 250, 240);
    expect(Array.from(toMNIST(a))).toEqual(Array.from(toMNIST(b)));
  });

  it("recovers MNIST digits drawn 10x larger off-centre well enough to keep the prediction", () => {
    const net = loadNet(model);
    let agree = 0;
    for (const s of samples) {
      const drawn = upscale(s.pixels, 8, 320, 60, 20);
      if (predict(net, toMNIST(drawn)).pred === predict(net, toInput(s)).pred) agree++;
    }
    // Measured: see the README; re-cropping to a 20 px box is close to, but
    // not exactly, how each MNIST digit was originally framed.
    expect(agree / samples.length).toBeGreaterThanOrEqual(0.9);
  });
});

describe("why centre of mass, not bounding-box centre", () => {
  it("an L shape's mass centre differs from its box centre, and toMNIST puts the mass at (14, 14)", () => {
    // A thick bar on top and a thin stem on the left: most of the ink is in
    // the bar, so centring the bounding box would leave the mass high.
    const img = blank(200, 200);
    rect(img, 20, 20, 180, 60); // 160 x 40 top bar
    rect(img, 20, 60, 50, 180); // 30 x 120 stem
    const x = toMNIST(img);
    const g = { width: 28, height: 28, data: x };
    const bb = boundingBox(g)!;
    const boxCentreY = (bb.y0 + bb.y1 - 1) / 2;
    const { cy } = centerOfMass(x, 28, 28);
    expect(Math.abs(cy - 14)).toBeLessThanOrEqual(0.5);
    expect(boxCentreY - cy).toBeGreaterThan(2); // the box sits well below the mass centre
  });

  it("area resampling preserves total ink up to the scale factor", () => {
    const img = blank(100, 100);
    rect(img, 10, 10, 90, 90);
    rect(img, 30, 30, 70, 70); // still 1.0, just overlapping
    const small = resampleArea(img, 10, 10, 90, 90, 20, 20);
    const inkIn = img.data.reduce((a, b) => a + b, 0);
    const inkOut = small.reduce((a, b) => a + b, 0);
    expect(inkOut).toBeCloseTo(inkIn * (20 / 80) ** 2, 9);
  });
});
