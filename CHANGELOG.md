# Changelog

## 0.4.0 — 2026-12-06

### Added
- `numpy_net.export`: `export_model` / `save_exported` write a trained `Sequential` as
  compact JSON (`numpy-net/v1`: float32 little-endian base64, `W` row-major `(in, out)`,
  Dropout dropped since it is the identity at eval); `load_exported` rebuilds it;
  `activations` returns every layer's output.
- `examples/export_web.py`: trains the demo model (784-128-10, L2 5e-4, 20 epochs, seed 0)
  and writes `web/public/model.json` + 30 MNIST test samples with NumPy's per-layer
  outputs; measured 98.14% test accuracy with float64 and with the exported float32
  weights (0 / 10,000 predictions changed).
- `web/`: browser demo at https://numpy-net.vercel.app — draw a digit, MNIST-style
  preprocessing (crop, 20 px box, centre of mass at (14, 14)), TypeScript forward pass,
  probabilities, hidden activations and per-unit input weights.
- Tests: export round trip, byte layout and float32 rounding bound (Python); TypeScript vs
  NumPy parity on all saved samples (max |Δlogit| 1.2e-14) and preprocessing (vitest).
  CI runs a `web` job (typecheck, test, build).
- `docs/web-demo.md`: export format, float32 error bound, why parity is ~1e-14, MNIST
  framing.

## 0.3.0 — 2026-12-05

### Added
- `Dropout` layer (inverted dropout, train/eval mode, `freeze_mask` for gradient checks).
- `SGD(weight_decay=λ)`: coupled L2 weight decay on weight matrices (biases excluded);
  `l2_penalty` / `add_l2_grads` helpers.
- `EarlyStopping` (patience, `min_delta`, best-weights restore) and
  `train(..., early_stopping=...)`, which records `best_epoch` / `stopped_epoch`.
- `Sequential.train()` / `.eval()` / `.training`, `state_dict()` / `load_state_dict()`.
- `examples/train_mnist.py`: `--weight-decay`, `--dropout`, `--early-stopping`; reports
  eval-mode train accuracy and the train–validation gap of the final weights.
- `docs/regularisation.md`: L2 gradient, coupled vs decoupled decay, dropout scaling and
  backward, early stopping as implicit L2.

### Changed
- `evaluate()` and `Sequential.predict()` run in eval mode (dropout off) and restore the
  previous mode.

## 0.2.0 — 2026-12-04

- MNIST loader (public mirrors, size + SHA-256 verified), mini-batch training utilities
  (`train_val_split`, `iterate_minibatches`, `evaluate`, step / cosine LR, `train`),
  `examples/train_mnist.py`, `docs/minibatch.md`.

## 0.1.0 — 2026-12-03

- Dense layer, ReLU / Sigmoid / Tanh, softmax cross-entropy and MSE, SGD with momentum,
  `Sequential`, He / Xavier init, finite-difference gradient checker, `docs/backprop.md`.
