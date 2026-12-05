# Changelog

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
