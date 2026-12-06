// Turn a drawing into an MNIST-style 28x28 input, following how MNIST itself
// was built: crop to the ink's bounding box, scale it (keeping aspect ratio)
// so the longer side is 20 px, then place it in a 28x28 field so its centre
// of mass sits at (14, 14). Values are ink intensity in [0, 1], the same as
// pixel / 255 in training (white digit on black).

export const SIZE = 28;
export const BOX = 20;

export interface Gray {
  width: number;
  height: number;
  data: Float64Array; // row-major, ink in [0, 1]
}

/** Ink intensity from canvas RGBA (we draw white on black, so use the red channel). */
export function fromRGBA(rgba: ArrayLike<number>, width: number, height: number): Gray {
  const data = new Float64Array(width * height);
  for (let i = 0; i < data.length; i++) data[i] = rgba[i * 4]! / 255;
  return { width, height, data };
}

export function boundingBox(img: Gray, threshold = 0.05): { x0: number; y0: number; x1: number; y1: number } | null {
  let x0 = img.width, y0 = img.height, x1 = -1, y1 = -1;
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < img.width; x++) {
      if (img.data[y * img.width + x]! > threshold) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  return x1 < 0 ? null : { x0, y0, x1: x1 + 1, y1: y1 + 1 }; // half-open
}

/** Area-average resample of the source rectangle [sx0,sx1) x [sy0,sy1) onto a
 * w x h grid: each output pixel is the mean of the source area it covers, so
 * downscaling a thick stroke gives the soft anti-aliased edges MNIST has. */
export function resampleArea(img: Gray, sx0: number, sy0: number, sx1: number, sy1: number, w: number, h: number): Float64Array {
  const out = new Float64Array(w * h);
  const fx = (sx1 - sx0) / w;
  const fy = (sy1 - sy0) / h;
  for (let oy = 0; oy < h; oy++) {
    const ya = sy0 + oy * fy, yb = ya + fy;
    for (let ox = 0; ox < w; ox++) {
      const xa = sx0 + ox * fx, xb = xa + fx;
      let sum = 0;
      for (let y = Math.floor(ya); y < Math.ceil(yb); y++) {
        const wy = Math.min(yb, y + 1) - Math.max(ya, y);
        if (wy <= 0 || y < 0 || y >= img.height) continue;
        for (let x = Math.floor(xa); x < Math.ceil(xb); x++) {
          const wx = Math.min(xb, x + 1) - Math.max(xa, x);
          if (wx <= 0 || x < 0 || x >= img.width) continue;
          sum += wx * wy * img.data[y * img.width + x]!;
        }
      }
      out[oy * w + ox] = sum / (fx * fy);
    }
  }
  return out;
}

export function centerOfMass(data: ArrayLike<number>, w: number, h: number): { cx: number; cy: number; mass: number } {
  let mass = 0, sx = 0, sy = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = data[y * w + x]!;
      mass += v;
      sx += v * x;
      sy += v * y;
    }
  }
  return mass > 0 ? { cx: sx / mass, cy: sy / mass, mass } : { cx: (w - 1) / 2, cy: (h - 1) / 2, mass: 0 };
}

/** Full pipeline. Returns 784 values in [0, 1]; all zeros for an empty drawing. */
export function toMNIST(img: Gray): Float64Array {
  const out = new Float64Array(SIZE * SIZE);
  const bb = boundingBox(img);
  if (!bb) return out;
  const bw = bb.x1 - bb.x0, bh = bb.y1 - bb.y0;
  const scale = BOX / Math.max(bw, bh);
  const w = Math.max(1, Math.round(bw * scale));
  const h = Math.max(1, Math.round(bh * scale));
  const small = resampleArea(img, bb.x0, bb.y0, bb.x1, bb.y1, w, h);
  const { cx, cy } = centerOfMass(small, w, h);
  // Integer shift so the centre of mass lands on (14, 14) in index coordinates
  // (the mean over MNIST's training images is 14.00 / 14.00).
  const dx = Math.round(14 - cx), dy = Math.round(14 - cy);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tx = x + dx, ty = y + dy;
      if (tx < 0 || ty < 0 || tx >= SIZE || ty >= SIZE) continue;
      out[ty * SIZE + tx] = Math.min(1, small[y * w + x]!);
    }
  }
  return out;
}
