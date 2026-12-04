# Mini-batch SGD, validation and LR schedules

## Mini-batch gradient

The training objective is the mean loss over all `n` training examples,
`L(θ) = (1/n) Σ_i ℓ(f(x_i; θ), y_i)`. Its exact gradient needs a pass over the
whole dataset per update. A mini-batch `B` of `m` examples drawn without
replacement gives the estimate

    g_B = (1/m) Σ_{i∈B} ∇θ ℓ(f(x_i; θ), y_i)

which is unbiased (`E[g_B] = ∇L`) with variance shrinking like `1/m`. Each
loss in `numpy_net/losses.py` already averages over the rows of its batch
(the `/ N` in `dZ = (P − Y) / N`), so `Dense.backward` produces exactly `g_B`
— no extra scaling is needed when the batch size changes.

`iterate_minibatches` draws a fresh permutation each epoch and slices it into
consecutive batches, so every example is used exactly once per epoch (the last
batch may be smaller unless `drop_last=True`). Reporting the epoch's training
loss as `Σ_B m_B · L_B / n` weights that short batch correctly.

## Momentum

`SGD(momentum=μ)` keeps a velocity per parameter:

    v ← μ v − η g_B
    θ ← θ + v

With a constant gradient `g`, `v` converges to `−η g / (1 − μ)`, so μ = 0.9
acts like a 10x larger step along consistent directions while noisy
components that flip sign between batches partially cancel.

## Learning-rate schedules

`train(..., schedule=f)` sets `optimizer.lr = f(epoch)` at the start of each
epoch (epochs counted from 0).

- `step_decay(η₀, factor, every)`: `η₀ · factor^⌊epoch / every⌋`
- `cosine_decay(η₀, E, η_min)`: `η_min + ½ (η₀ − η_min)(1 + cos(π · epoch / (E − 1)))`,
  i.e. `η₀` on the first epoch and `η_min` on the last

Decaying the step size shrinks the noise in `η g_B` late in training, letting
SGD settle into a minimum instead of bouncing around it. With `η_min = 0`
the final epoch makes no updates at all, which is visible in the MNIST loss
curve (epochs 19 and 20 are identical to 4 decimals).

## Train / validation / test

`train_val_split` shuffles once with a seeded generator and holds out a fixed
number of training examples. Hyperparameters and "best epoch" are judged on
validation only; the official test set is evaluated once at the end by
`examples/train_mnist.py`, so the reported test accuracy is not tuned on.
`evaluate` runs the forward pass in batches of 1000 to bound memory and
returns the same mean loss / accuracy as a single full-batch pass (tested).
