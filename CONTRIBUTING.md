# Development notes

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest -q
```

Only `numpy` and `pytest` are allowed as dependencies.

## Adding a layer or loss

1. Implement `forward` (cache whatever `backward` needs) and `backward(dout)`
   returning the input gradient; put parameter gradients in `self.grads`
   with the same keys as `self.params`.
2. Write the derivation in [docs/backprop.md](docs/backprop.md) before or
   alongside the code.
3. Add a gradient-check test with `check_layer_grads` / `check_loss_grad`
   requiring relative error `< 1e-7` in float64. If the op has a kink
   (ReLU, max, abs), keep test inputs away from it.
4. If the op uses `exp` / `log`, add a test with extreme inputs (±1e4 or
   larger) that asserts finite outputs and gradients.

## Layers with train/eval behaviour (Dropout and friends)

1. Give the layer a `training` attribute (default `True`). `Sequential.train()`
   / `.eval()` flip every layer that has one, and `evaluate()` / `predict()`
   always run in eval mode, so no other wiring is needed.
2. Randomness must come from an injected `rng` (`np.random.default_rng`), never
   the global NumPy state, so runs are reproducible from `--seed`.
3. Gradient-check it deterministically: once in eval mode, and once in training
   mode with the randomness frozen (see `Dropout.freeze_mask` and
   `tests/test_regularization.py`). A finite-difference check over a fresh
   random mask per evaluation is meaningless.
4. Add a statistical test for the property the scaling is meant to preserve
   (for dropout: the mean activation, within 1% over ~10^5 units).

## Regularisers that change the objective

Anything added to the loss (like the L2 term) needs a test that gradient-checks
the *full* objective — data loss plus penalty — against
`backward()` + the regulariser's gradient, as
`test_l2_gradient_check_full_objective` does. Reported train/val/test losses
stay data-loss only, so runs with and without the penalty are comparable.

## Datasets and tests

Tests and CI never touch the network. Dataset code is tested with tiny
synthetic IDX files written to `tmp_path` and served through `file://`
mirror URLs (see `tests/test_datasets.py`), so the download, checksum and
cache paths run offline in well under a second.

Downloaded data lives in `./data` (gitignored) or `$NUMPY_NET_DATA`. Every
file a loader fetches must be pinned by byte size and SHA-256 in the source;
a mismatch is an error, never a warning.

## Results in the README

Only numbers produced by a script in `examples/` that anyone can rerun go in
the README, together with the command, seed and environment. For trained
models, report test accuracy from a single evaluation after training; choose
hyperparameters and epochs on the validation split only.
