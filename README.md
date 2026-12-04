# numpy-net

[![CI](https://github.com/MechStudents2029/numpy-net/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/numpy-net/actions/workflows/ci.yml)
![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small neural network library written from scratch in Python + NumPy, built to
understand backpropagation end to end. Every gradient is derived by hand
([docs/backprop.md](docs/backprop.md)) and verified numerically with a
finite-difference gradient checker in the test suite.

Dependencies: `numpy` (runtime) and `pytest` (tests). No autograd, no frameworks.

## What's in it

| module | contents |
|---|---|
| `numpy_net/layers.py` | `Dense` (fully connected) with forward/backward |
| `numpy_net/activations.py` | `ReLU`, `Sigmoid` (overflow-safe), `Tanh` |
| `numpy_net/losses.py` | stable `softmax`, fused `SoftmaxCrossEntropy` (gradient `p − y`), `MSELoss` |
| `numpy_net/optim.py` | `SGD` with optional momentum |
| `numpy_net/model.py` | `Sequential` with mini-batch `fit` / `predict` |
| `numpy_net/init.py` | He-normal and Xavier-uniform initialisers |
| `numpy_net/gradcheck.py` | central-difference numerical gradients + relative error |
| `numpy_net/datasets.py` | MNIST download (public mirrors, size + SHA-256 verified, cached in `./data`) and a NumPy IDX parser |
| `numpy_net/train.py` | train/val split, shuffled mini-batches, accuracy, batched `evaluate`, step / cosine LR schedules, `train` loop with per-epoch history |

## The math in one screen

Full derivations: [docs/backprop.md](docs/backprop.md).

- Dense `Y = XW + b`: `dW = Xᵀ dY`, `db = Σ_rows dY`, `dX = dY Wᵀ`
- Activations: `dx = dy ⊙ f'(x)` — ReLU `1[x>0]`, sigmoid `σ(1−σ)`, tanh `1−tanh²`
- Softmax + cross-entropy on logits: `dZ = (softmax(Z) − Y) / N`, computed with the max-shift / log-softmax trick so huge logits don't overflow
- MSE: `dŶ = 2(Ŷ − Y) / M`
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

## Roadmap

- [x] **Day 1** — Dense, activations, softmax-CE / MSE, SGD + momentum, Sequential, He/Xavier init, gradient checker, tests, CI, backprop derivations
- [x] **Day 2** — MNIST loader (no extra deps, checksum-verified), mini-batch training utilities, MLP at 97.98% / 98.25% measured test accuracy
- [ ] **Day 3** — experiments: L2 / dropout regularisation, Adam, batch norm (each gradchecked)
- [ ] **Day 4** — browser demo deployed on Vercel

## Limitations

- CPU-only NumPy, float64, no GPU and no autograd — gradients are written per layer by hand.
- Only dense layers so far (no conv / recurrent layers).
- XOR is a sanity check, not a benchmark; see the MNIST section for real-dataset numbers.
- No regularisation yet, so the MNIST MLPs overfit after ~10 epochs (validation loss rises while training loss keeps falling).
- The gradient checker loops over every parameter in Python, so it's meant for small test-sized layers.

## License

MIT
