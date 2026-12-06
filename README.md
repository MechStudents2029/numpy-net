# numpy-net

[![CI](https://github.com/MechStudents2029/numpy-net/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/numpy-net/actions/workflows/ci.yml)
![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small neural network library written from scratch in Python + NumPy, built to
understand backpropagation end to end. Every gradient is derived by hand
([docs/backprop.md](docs/backprop.md)) and verified numerically with a
finite-difference gradient checker in the test suite.

**Live demo: [numpy-net.vercel.app](https://numpy-net.vercel.app)** — draw a
digit and a 784-128-10 network trained with this library classifies it in your
browser (forward pass in plain TypeScript, weights exported from NumPy).

[![Browser demo: a drawn 7 classified at 100%, with the 28x28 input, class probabilities and hidden-layer activations](docs/screenshots/demo.png)](https://numpy-net.vercel.app)

Dependencies: `numpy` (runtime) and `pytest` (tests). No autograd, no frameworks.

## What's in it

| module | contents |
|---|---|
| `numpy_net/layers.py` | `Dense` (fully connected) with forward/backward; inverted `Dropout` (train/eval mode) |
| `numpy_net/activations.py` | `ReLU`, `Sigmoid` (overflow-safe), `Tanh` |
| `numpy_net/losses.py` | stable `softmax`, fused `SoftmaxCrossEntropy` (gradient `p − y`), `MSELoss` |
| `numpy_net/optim.py` | `SGD` with optional momentum and coupled L2 `weight_decay` |
| `numpy_net/model.py` | `Sequential` with mini-batch `fit` / `predict`, `train()` / `eval()` modes, `state_dict()` snapshots |
| `numpy_net/regularization.py` | `l2_penalty` / `add_l2_grads`, `EarlyStopping` with best-weights restore |
| `numpy_net/init.py` | He-normal and Xavier-uniform initialisers |
| `numpy_net/gradcheck.py` | central-difference numerical gradients + relative error |
| `numpy_net/datasets.py` | MNIST download (public mirrors, size + SHA-256 verified, cached in `./data`) and a NumPy IDX parser |
| `numpy_net/export.py` | export a trained `Sequential` to compact JSON (float32, base64) and load it back; per-layer `activations` |
| `web/` | static browser demo (TypeScript, Vite): MNIST-style preprocessing of a drawing, forward pass, probabilities, hidden units |
| `numpy_net/train.py` | train/val split, shuffled mini-batches, accuracy, batched `evaluate`, step / cosine LR schedules, `train` loop with per-epoch history |

## The math in one screen

Full derivations: [docs/backprop.md](docs/backprop.md).

- Dense `Y = XW + b`: `dW = Xᵀ dY`, `db = Σ_rows dY`, `dX = dY Wᵀ`
- Activations: `dx = dy ⊙ f'(x)` — ReLU `1[x>0]`, sigmoid `σ(1−σ)`, tanh `1−tanh²`
- Softmax + cross-entropy on logits: `dZ = (softmax(Z) − Y) / N`, computed with the max-shift / log-softmax trick so huge logits don't overflow
- MSE: `dŶ = 2(Ŷ − Y) / M`
- L2: `∂/∂W (λ/2)||W||² = λW`; inverted dropout `y = h ⊙ m / (1−p)`, so `E[y] = h`, backward `dh = dy ⊙ m / (1−p)` ([docs/regularisation.md](docs/regularisation.md))
- Gradient check: `(f(x+ε) − f(x−ε)) / 2ε` with `ε = 1e-5`, relative error `|a−n| / max(|a|+|n|, 1e-12)`, must be `< 1e-7`

## Quickstart

```bash
git clone https://github.com/MechStudents2029/numpy-net
cd numpy-net
pip install -e ".[test]"
pytest -q
python examples/xor.py
python examples/train_mnist.py   # downloads MNIST (~11 MB) on first run
```

```python
import numpy as np
from numpy_net import Dense, Tanh, Sequential, SoftmaxCrossEntropy, SGD

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0])

rng = np.random.default_rng(0)
model = Sequential([Dense(2, 8, rng=rng), Tanh(), Dense(8, 2, init="xavier", rng=rng)])
history = model.fit(X, y, SoftmaxCrossEntropy(),
                    SGD(model.layers, lr=0.5, momentum=0.9), epochs=500, rng=rng)
print(model.predict(X).argmax(axis=1))  # [0 1 1 0]
```

## Measured results

Measured on Dec 3, 2026 (Python 3.13.5, NumPy 2.5.5, CPU). Reproduce with the
commands shown.

**XOR** — `python examples/xor.py` (2-8-2 tanh net, softmax-CE, SGD lr 0.5,
momentum 0.9, full batch, seed 0):

| epoch | 1 | 50 | 100 | 250 | 500 |
|---|---|---|---|---|---|
| train loss | 0.693085 | 0.000730 | 0.000474 | 0.000310 | 0.000200 |

Accuracy 100% (predictions `[0, 1, 1, 0]`). Across seeds 0–4 the final loss
was 0.000148–0.000202 with 100% accuracy every time.

**Gradient check** — `python examples/gradcheck_report.py` (max relative error,
analytic vs central difference, ε = 1e-5):

| gradient | rel. error |
|---|---|
| Dense dx / dW / db | 1.08e-10 / 1.19e-10 / 1.50e-12 |
| ReLU dx | 1.00e-09 |
| Sigmoid dx | 1.46e-10 |
| Tanh dx | 5.49e-10 |
| SoftmaxCrossEntropy dlogits | 8.31e-11 |
| MSELoss dpred | 1.82e-10 |

## MNIST

`python examples/train_mnist.py` downloads the four original MNIST IDX files
(~11 MB, from the public `ossci-datasets` S3 mirror with a GCS fallback),
checks each file's byte size and SHA-256, caches them in `./data` (gitignored;
override with `--data-dir` or `$NUMPY_NET_DATA`) and parses them with NumPy —
no `torchvision`, no `tensorflow`, no extra dependencies.

Setup for every run below: pixels scaled to [0, 1]; 5,000 of the 60,000
training images held out as a validation split (seeded shuffle), 55,000 used
for training; ReLU hidden layers (He init), Xavier-init output layer,
softmax cross-entropy; SGD lr 0.1, momentum 0.9, batch size 128, cosine LR
decay to 0 over 20 epochs. The 10,000-image test set is evaluated exactly
once, after the last epoch (no checkpoint picked on test).

Measured on Dec 4, 2026, Python 3.13.5, NumPy 2.5.5, float64, 8-vCPU Intel
Xeon (CPU only):

| model | params | epochs | seed | best val acc | test acc | test loss | train time |
|---|---|---|---|---|---|---|---|
| softmax regression 784-10 (baseline) | 7,850 | 20 | 0 | 92.28% | 92.63% | 0.2656 | 3.5 s |
| MLP 784-128-10 | 101,770 | 20 | 0 | 97.76% | **97.98%** | 0.0630 | 12.0 s |
| MLP 784-256-128-10 | 235,146 | 20 | 0 | 98.14% | **98.25%** | 0.0724 | 25.5 s |

784-128-10 over seeds 0 / 1 / 2: test accuracy 97.98% / 97.99% / 97.90%
(mean 97.96%), train time 12.0 / 12.5 / 12.1 s.

Loss curve, 784-128-10, seed 0:

| epoch | 1 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| lr | 0.1000 | 0.0895 | 0.0541 | 0.0161 | 0.0000 |
| train loss | 0.2700 | 0.0442 | 0.0102 | 0.0051 | 0.0044 |
| val loss | 0.1411 | 0.0950 | 0.0811 | 0.0840 | 0.0836 |
| val acc | 95.48% | 96.94% | 97.56% | 97.68% | 97.74% |

Per-digit test accuracy, 784-128-10, seed 0 (printed by the same script;
a rerun reproduced 97.98% exactly):

| digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| test acc | 99.18% | 99.12% | 97.58% | 98.22% | 98.07% | 97.42% | 97.60% | 97.67% | 97.95% | 96.83% |

What the numbers say: one hidden layer cuts the test error of the linear
baseline from 7.4% to 2.0%. Training loss keeps falling to ~0.004 while
validation loss bottoms out around epoch 10 — the net is memorising the
training set (99.99% train accuracy) with no regularisation, which is what
Day 3's L2 / dropout experiments are for. The second hidden layer buys another
~0.3 points for 2.3x the parameters and ~2x the time.

Reproduce:

```bash
python examples/train_mnist.py --epochs 20 --hidden                 # 784-10 baseline
python examples/train_mnist.py --epochs 20                          # 784-128-10 (default)
python examples/train_mnist.py --epochs 20 --hidden 256 128         # 784-256-128-10
python examples/train_mnist.py --epochs 20 --seed 1 --json run.json # full per-epoch history
```

Mini-batch SGD, the train/val protocol and the LR schedule are written up in
[docs/minibatch.md](docs/minibatch.md).
## Regularisation (Day 3)

Same setup as the MNIST table above (784-256-128-10, 20 epochs, SGD lr 0.1,
momentum 0.9, batch 128, cosine decay, 55k/5k split, seed 0), adding
coupled L2 weight decay (`--weight-decay λ`, weights only), inverted dropout
after each hidden ReLU (`--dropout p`) and early stopping on validation loss
with patience 3 and best-weights restore (`--early-stopping 3`). Train and
validation numbers below are for the **final weights** (the restored best
epoch when early stopping), evaluated in eval mode; "best val epoch" is the
epoch with the lowest validation loss. Test set evaluated once per run.

Measured on Dec 5, 2026, Python 3.13.5, NumPy 2.5.5, float64, 8-vCPU Intel
Xeon (CPU only):

| regularisation | epochs run | best val epoch | train acc | val acc | train–val acc gap | val − train loss | test acc | test loss | time |
|---|---|---|---|---|---|---|---|---|---|
| none (Day 2 baseline, rerun) | 20 | 7 | 100.00% | 98.06% | 1.94 pts | 0.0962 | 98.25% | 0.0724 | 28.5 s |
| L2 λ = 1e-4 | 20 | 7 | 100.00% | 98.22% | 1.78 pts | 0.0739 | 98.35% | 0.0579 | 27.9 s |
| L2 λ = 5e-4 | 20 | 17 | 99.95% | 98.12% | 1.83 pts | 0.0529 | **98.37%** | **0.0496** | 27.6 s |
| dropout p = 0.2 | 20 | 14 | 99.93% | 98.12% | 1.81 pts | 0.0727 | 98.25% | 0.0656 | 23.6 s |
| dropout p = 0.5 | 20 | 18 | 98.94% | 97.36% | 1.58 pts | 0.0581 | 97.60% | 0.0831 | 30.9 s |
| dropout 0.2 + L2 1e-4 | 20 | 18 | 99.91% | 97.98% | 1.93 pts | 0.0646 | 98.36% | 0.0578 | 30.5 s |
| early stopping (patience 3) | 10 (stopped) | 7 | 99.74% | 97.88% | 1.86 pts | 0.0744 | 98.09% | 0.0689 | 12.8 s |
| dropout 0.2 + L2 1e-4 + early stopping | 17 (stopped) | 14 | 99.85% | 97.96% | 1.89 pts | 0.0624 | 98.36% | 0.0572 | 21.4 s |

What the numbers say (single seed, so read accuracy differences of ~0.1
point as noise — Day 2's 784-128-10 varied 97.90–97.99% across three
seeds):

- **Loss, not accuracy, is where regularisation shows up.** Unregularised,
  validation loss bottoms at epoch 7 (0.0837) and climbs to 0.0967 by epoch 20
  while train loss goes to 0.0005. With L2 λ = 5e-4 the best validation epoch
  moves to 17, validation loss ends at 0.0643, and test loss drops from 0.0724
  to 0.0496 (−31%); test accuracy moves 98.25% → 98.37%.
- **Dropout 0.2** delays the validation-loss minimum from epoch 7 to 14 and
  lowers test loss to 0.0656, at the same 98.25% test accuracy. **p = 0.5**
  is too strong for this width and 20 epochs: it has the smallest
  train–val gap but under-fits (97.60% test).
- **Early stopping alone** stops at epoch 10, restores epoch 7 and takes
  12.8 s instead of 28.5 s, but scores lower (98.09%): it stops while the
  cosine schedule's LR is still high, so it gives up the low-LR epochs that
  the other runs benefit from. Combined with dropout + L2 it stopped at 17,
  restored 14 and matched the full 20-epoch run (98.36%) in 75% of the time.
- The train–val **accuracy** gap barely moves (1.6–1.9 points in every run)
  because training accuracy saturates near 100% in all of them; the
  val − train **loss** gap (0.096 → 0.053 with L2 5e-4) is the more telling
  overfitting measure here.

Validation loss per epoch, seed 0 (from the `--json` histories; train loss
is the running mean over the epoch's batches, i.e. measured *with* dropout
active for the dropout run):

| epoch | 1 | 5 | 7 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|
| none — train loss | 0.2504 | 0.0332 | 0.0141 | 0.0019 | 0.0006 | 0.0005 |
| none — val loss | 0.1339 | 0.1043 | **0.0837** | 0.0902 | 0.0963 | 0.0967 |
| L2 5e-4 — train loss | 0.2545 | 0.0551 | 0.0407 | 0.0256 | 0.0135 | 0.0114 |
| L2 5e-4 — val loss | 0.1392 | 0.0997 | 0.0833 | 0.0754 | 0.0644 | 0.0643 |
| dropout 0.2 — train loss | 0.3180 | 0.0767 | 0.0596 | 0.0355 | 0.0177 | 0.0167 |
| dropout 0.2 — val loss | 0.1420 | 0.0922 | 0.0840 | 0.0849 | 0.0769 | 0.0765 |

Without regularisation the training loss is driven to 0.0005 and the
validation loss turns upward after epoch 7 — the classic overfitting U. L2
keeps the training loss ~20x higher at the end (the penalty stops the
weights growing to fit every last example) and the validation loss keeps
falling until the learning rate reaches ~0.

**Is the L2 gain more than seed noise?** Same two configurations rerun with
seeds 1 and 2 (seed changes the init, the train/val split and the batch
order):

| 784-256-128-10, 20 epochs | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| none — test acc | 98.25% | 98.33% | 98.33% | 98.30% |
| L2 λ = 5e-4 — test acc | 98.37% | 98.44% | 98.42% | 98.41% |
| none — test loss | 0.0724 | 0.0689 | 0.0697 | 0.0703 |
| L2 λ = 5e-4 — test loss | 0.0496 | 0.0506 | 0.0484 | 0.0495 |
| none — best val-loss epoch | 7 | 9 | 10 | |
| L2 λ = 5e-4 — best val-loss epoch | 17 | 18 | 19 | |

L2 wins on every seed: +0.11 points of test accuracy on average (small, but
consistent) and ~30% lower test loss, and it moves the validation-loss minimum
from epochs 7–10 to 17–19, i.e. the model stops overfitting within the
20-epoch budget. Reproduce with `--seed 1` / `--seed 2`.

Reproduce:

```bash
python examples/train_mnist.py --epochs 20 --hidden 256 128                         # none
python examples/train_mnist.py --epochs 20 --hidden 256 128 --weight-decay 5e-4
python examples/train_mnist.py --epochs 20 --hidden 256 128 --dropout 0.2
python examples/train_mnist.py --epochs 20 --hidden 256 128 --early-stopping 3
python examples/train_mnist.py --epochs 20 --hidden 256 128 --dropout 0.2 --weight-decay 1e-4 --early-stopping 3
```

Derivations (L2 gradient, coupled vs decoupled decay, why dropout scales by
`1/(1−p)`, early stopping as implicit L2) are in
[docs/regularisation.md](docs/regularisation.md).

## Browser demo (Day 4)

[numpy-net.vercel.app](https://numpy-net.vercel.app) runs a model trained by
this repo entirely client-side:

1. **Train + export** — `python examples/export_web.py` trains 784-128-10
   (ReLU, SGD lr 0.1 + momentum 0.9, cosine LR, batch 128, 20 epochs,
   L2 5e-4, seed 0) and writes `web/public/model.json` with
   `numpy_net.export` — float32 weights, base64, `W` row-major `(in, out)`,
   531 KB — plus `web/public/samples.json`, 30 MNIST test digits (3 per
   class) with NumPy's output for every layer.
2. **Preprocess** (`web/src/preprocess.ts`) — the drawing is framed the way
   MNIST was built: crop to the ink, area-average down so the longer side is
   20 px (aspect kept), then shift so the centre of mass is at (14, 14)
   (the mean over MNIST training images is 14.00, 14.00). Ink in [0, 1],
   the same as `pixel / 255` in training.
3. **Forward pass** (`web/src/net.ts`) — `x W + b`, ReLU, `x W + b`,
   softmax, in plain loops (zero pixels skipped). The page shows the class
   probabilities, all 128 hidden activations, and the input weights of any
   hidden unit you click.

Measured on Dec 6, 2026 (Python 3.13.5, NumPy 2.5.5, CPU, 10.4 s to train):

| | value |
|---|---|
| test accuracy, float64 weights | 98.14% |
| test accuracy, exported float32 weights | 98.14% (test loss 0.0637) |
| test predictions changed by float32 rounding | 0 / 10,000 |
| max \|logit\| difference, TypeScript vs NumPy, 30 saved samples | 1.2e-14 |
| max \|hidden activation\| difference, same samples | 7.1e-15 |
| saved samples upscaled 8x, pasted off-centre, re-preprocessed: same prediction | 30 / 30 |

Same architecture without L2 was 97.98% (Day 2), so 5e-4 weight decay is
worth +0.16 points here (single seed; Day 3 measured ~0.1 point seed noise).

Why float32 is safe, why the browser matches NumPy to ~1e-14, and why the
digit is centred by mass: [docs/web-demo.md](docs/web-demo.md).

The JS tests (`web/test/`) check the TypeScript forward pass against NumPy's
saved outputs (tolerance 1e-9), base64 decoding, softmax stability and the
preprocessing (bounding box, 20 px box, centre of mass, translation
invariance). `web/scripts/smoke.mjs` draws digits with real mouse events in
headless Chrome; drawn 0 / 1 / 7 were predicted 0 (99.4%), 1 (99.5%) and
7 (100.0%).

```bash
python examples/export_web.py   # retrain + export (~10-15 s)
cd web && npm ci
npm test                        # JS vs NumPy parity + preprocessing
npm run dev                     # http://localhost:5173
```

## Roadmap

- [x] **Day 1** — Dense, activations, softmax-CE / MSE, SGD + momentum, Sequential, He/Xavier init, gradient checker, tests, CI, backprop derivations
- [x] **Day 2** — MNIST loader (no extra deps, checksum-verified), mini-batch training utilities, MLP at 97.98% / 98.25% measured test accuracy
- [x] **Day 3** — regularisation: L2 weight decay, inverted dropout, early stopping (each tested / gradchecked), measured on MNIST
- [x] **Day 4** — browser demo on Vercel: weight export, TypeScript forward pass checked against NumPy, MNIST-style preprocessing
- [ ] **Next** — Adam, batch norm (each gradchecked)

## Limitations

- CPU-only NumPy, float64, no GPU and no autograd — gradients are written per layer by hand.
- Only dense layers so far (no conv / recurrent layers).
- XOR is a sanity check, not a benchmark; see the MNIST section for real-dataset numbers.
- Most regularisation rows are single-seed (only "none" vs "L2 5e-4" was repeated over 3 seeds); differences of ~0.1 point in test accuracy between single runs are within seed-to-seed noise.
- The demo is trained on MNIST only: mouse/finger strokes have uniform width and no pen pressure, so unusual handwriting (or several digits at once) can be misclassified; the 30/30 preprocessing check uses real MNIST digits, not drawings.
- The gradient checker loops over every parameter in Python, so it's meant for small test-sized layers.

## License

MIT
