# From NumPy to the browser

How the [demo](https://numpy-net.vercel.app) runs a network trained with
numpy-net, and why its outputs match NumPy's.

## 1. What gets exported

`numpy_net.export.export_model` walks `model.layers` and writes one JSON
object per layer:

- `Dense` → `{"type": "dense", "in", "out", "W", "b"}`. `W` is the
  `(in, out)` matrix in row-major order, so element `W[i, j]` is float number
  `i * out + j`. That is the layout `Dense.forward` already uses
  (`y = x @ W + b`), so the browser loop reads it directly with no transpose.
- `ReLU` / `Sigmoid` / `Tanh` → `{"type": "relu"}` etc.
- `Dropout` → nothing. Inverted dropout scales at *train* time
  (`h ⊙ m / (1−p)`), so at eval time it is the identity and can be removed
  without changing the output. (Classic, non-inverted dropout would need the
  weights multiplied by `1−p` at export instead.)

Numbers are float32, little-endian, base64. Float32 halves the file
(784·128 + 128 + 128·10 + 10 = 101,770 weights → 407,080 bytes; the whole
`model.json` is 543,390 bytes) and is a single `fetch`. Base64 costs 4/3 the
bytes, but it keeps the model in one human-inspectable file next to its
training metadata, and compression wins most of it back: Vercel serves the
file Brotli-compressed at 403,966 bytes on the wire (measured Dec 6, 2026),
about the size of the raw float32 bytes.

## 2. Why float32 doesn't change the answers

Rounding a weight to float32 changes it by at most `u = 2⁻²⁴ ≈ 6e-8`
relative. For one dense layer the output error is bounded by

    |Δy_j| ≤ u · (Σᵢ |xᵢ| |Wᵢⱼ| + |bⱼ|)

ReLU is 1-Lipschitz (`|relu(a) − relu(b)| ≤ |a − b|`), so the hidden error
passes to the next layer unamplified, which adds `|Δh| · |W₂|`.
`tests/test_export.py::test_float32_export_error_is_within_the_rounding_bound`
checks the measured error against this bound. A predicted class can only
change when the top two logits are closer than the bound; for the demo model
that happened on 0 of the 10,000 MNIST test images (98.14% accuracy either
way).

## 3. Why the browser matches NumPy to ~1e-14

The parity test (`web/test/parity.test.ts`) does not compare against the
original float64 model; it compares against NumPy running the *same float32
weights* upcast to float64 (`load_exported`), which is exactly what the
browser does: `Float32Array` values are read into JavaScript numbers
(float64) and summed in float64. The only remaining difference is summation
order — NumPy's BLAS matmul blocks and vectorises the sum, the TypeScript
loop goes input by input — and float64 addition isn't associative, so the
results differ at the level of float64 rounding: measured max |Δlogit| 1.2e-14
over 30 MNIST test digits. Skipping zero pixels in the loop (`if (xi === 0)
continue`) is exact: adding `0 · W` never changes a float sum.

## 4. Making a drawing look like MNIST

The network only ever saw MNIST's framing, so the drawing is put into the
same frame (`web/src/preprocess.ts`), following how MNIST was built:

1. **Crop** to the bounding box of the ink.
2. **Scale** so the longer side is 20 px, keeping the aspect ratio (a "1"
   stays thin). Area averaging — each output pixel is the mean of the
   source area it covers — turns the hard-edged canvas stroke into the soft
   grey edges MNIST digits have, and preserves total ink.
3. **Centre by mass**: shift (by whole pixels) so the intensity-weighted
   centroid lands at (14, 14). Centring the bounding box instead would leave
   a "7" top-heavy (most of its ink is in the top bar); MNIST's own
   centroids average 14.00 / 14.00 over the training set. The shift can push
   ink off the 28x28 field for very lopsided shapes, which MNIST accepts too.

Without step 3, a digit drawn in a corner would look nothing like the
training data — a dense network has no translation invariance of its own.
The preprocessing test feeds MNIST test digits upscaled 8x and pasted
off-centre back through the pipeline; all 30 saved samples keep their
prediction.
