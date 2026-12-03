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

## Roadmap

- [x] **Day 1** — Dense, activations, softmax-CE / MSE, SGD + momentum, Sequential, He/Xavier init, gradient checker, tests, CI, backprop derivations
- [ ] **Day 2** — MNIST loader (no extra deps) and training to a measured test accuracy
- [ ] **Day 3** — experiments: L2 / dropout regularisation, Adam, batch norm (each gradchecked)
- [ ] **Day 4** — browser demo deployed on Vercel

## Limitations

- CPU-only NumPy, float64, no GPU and no autograd — gradients are written per layer by hand.
- Only dense layers so far (no conv / recurrent layers).
- XOR is a sanity check, not a benchmark; real-dataset numbers come with Day 2.
- The gradient checker loops over every parameter in Python, so it's meant for small test-sized layers.

## License

MIT
