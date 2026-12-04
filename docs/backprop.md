# Backpropagation, derived

Notation: a batch of `N` examples is a matrix `X` of shape `(N, d_in)`; rows are
examples. `L` is a scalar loss (mean over the batch). For any array `A`,
`dA` means `∂L/∂A` and has the same shape as `A`. Every layer receives
`dout = ∂L/∂(its output)` and must return `∂L/∂(its input)`.

## 1. Dense layer

Forward: `Y = X W + b`, with `W: (d_in, d_out)`, `b: (d_out,)` broadcast over rows.

Elementwise, `Y[n,j] = Σ_i X[n,i] W[i,j] + b[j]`. By the chain rule:

- `∂L/∂W[i,j] = Σ_n dY[n,j] · X[n,i]`  →  **`dW = Xᵀ dY`**
- `∂L/∂b[j] = Σ_n dY[n,j]`  →  **`db = Σ_rows dY`** (the bias is shared by every row, so gradients add)
- `∂L/∂X[n,i] = Σ_j dY[n,j] · W[i,j]`  →  **`dX = dY Wᵀ`**

Shape check: `Xᵀ dY` is `(d_in, N)(N, d_out) = (d_in, d_out)` ✓; `dY Wᵀ` is
`(N, d_out)(d_out, d_in) = (N, d_in)` ✓. The layer caches `X` during forward.

## 2. Activations

Element-wise `y = f(x)` gives `dx = dy ⊙ f'(x)`.

| activation | f(x) | f'(x) (as implemented) |
|---|---|---|
| ReLU | `max(0, x)` | `1[x > 0]` (subgradient 0 at x = 0) |
| sigmoid | `σ(x) = 1 / (1 + e^{-x})` | `σ(x)(1 − σ(x))`, reusing the cached output |
| tanh | `tanh(x)` | `1 − tanh²(x)`, reusing the cached output |

Sigmoid is computed as `1/(1+e^{-x})` for `x ≥ 0` and `e^{x}/(1+e^{x})` for
`x < 0`, so `exp` is only ever called on non-positive numbers and cannot overflow.

## 3. Softmax + cross-entropy: why the gradient is `p − y`

For one example with logits `z ∈ ℝ^C` and one-hot target `y`:

```
p_k = e^{z_k} / Σ_j e^{z_j}          (softmax)
ℓ   = −Σ_k y_k log p_k               (cross-entropy)
```

Write `log p_k = z_k − log Σ_j e^{z_j}`. Then

```
∂ log p_k / ∂z_i = δ_ki − p_i
∂ℓ/∂z_i = −Σ_k y_k (δ_ki − p_i) = −y_i + p_i Σ_k y_k = p_i − y_i
```

using `Σ_k y_k = 1`. With the batch mean `L = (1/N) Σ_n ℓ_n`:

**`dZ = (P − Y) / N`.**

Fusing the two ops matters: the softmax Jacobian alone is a dense `C × C`
matrix `diag(p) − p pᵀ`, but composed with cross-entropy it collapses to a
subtraction. It also avoids computing `log(p)` after `p` has underflowed to 0.

### Numerical stability

Softmax is invariant to adding a constant to every logit, so we subtract the
row max `m = max_j z_j` first: `p_k = e^{z_k − m} / Σ_j e^{z_j − m}`. All
exponents are ≤ 0, so nothing overflows, and at least one term is `e^0 = 1`, so
the denominator never underflows to 0. The loss uses log-softmax directly:
`log p_k = (z_k − m) − log Σ_j e^{z_j − m}`. The tests feed logits of `1e4`
and `1e6` and check the results are finite and correct.

## 4. Mean squared error

`L = (1/M) Σ (ŷ − y)²` over all `M` elements, so **`dŶ = 2(Ŷ − Y) / M`**.

## 5. Chaining it together

`Sequential.backward` walks the layers in reverse, feeding each layer's
returned input gradient into the previous layer as its `dout`. This is just
the chain rule applied once per layer: `∂L/∂X₀ = J₁ᵀ J₂ᵀ … J_kᵀ ∂L/∂X_k`,
evaluated right to left as vector–Jacobian products, never building a Jacobian.

## 6. SGD with momentum

```
v ← μ v − η g
θ ← θ + v
```

With `μ = 0` this is plain SGD (`θ ← θ − η g`). Momentum averages gradients over
roughly `1/(1−μ)` steps, which damps oscillation across steep directions.

## 7. Gradient checking

To verify an analytic gradient `a = ∂f/∂x`, estimate each entry numerically
with **central differences**:

```
n_i = (f(x + ε e_i) − f(x − ε e_i)) / (2ε)
```

**Why central and not forward differences?** Taylor-expand:
`f(x ± ε) = f(x) ± ε f' + ε²/2 f'' ± ε³/6 f''' + …`. The forward difference
`(f(x+ε) − f(x))/ε = f' + ε/2 f'' + …` has error `O(ε)`. In the central
difference the even terms cancel: `f' + ε²/6 f''' + …`, error `O(ε²)`. With
`ε = 1e-5` that is ~1e-10 instead of ~1e-5.

**Choice of ε.** Two errors compete. Truncation error shrinks like `ε²`, but
round-off error grows like `δ_mach · |f| / ε` (float64 `δ_mach ≈ 1.1e-16`)
because we subtract two nearly equal numbers. The total is minimised around
`ε ≈ δ_mach^{1/3} ≈ 5e-6`; we use `ε = 1e-5`. Everything runs in float64 —
in float32 gradient checks are much less informative.

**Relative error.** Absolute differences are meaningless without scale (an error
of 1e-6 is huge if the gradient is 1e-8). We report

```
rel = max_i |a_i − n_i| / max(|a_i| + |n_i|, 1e-12)
```

The floor avoids 0/0 when both are exactly zero (e.g. a dead ReLU unit).
Rule of thumb in float64: `< 1e-7` is correct, `1e-7 … 1e-4` deserves a look,
`> 1e-4` is almost certainly a bug. The tests require `< 1e-7`.

**How layers are checked.** For a layer `g`, pick a fixed random `R` the
shape of the output and check the scalar `f(x) = Σ g(x) ⊙ R`. Then
`∂f/∂out = R`, so calling `backward(R)` gives the analytic `dx`, `dW`, `db` —
this tests the vector–Jacobian product for an arbitrary upstream gradient, not
just a sum.

**Kinks.** ReLU is not differentiable at 0; if `x_i ± ε` straddles 0 the
numerical estimate is wrong even though the code is right. The tests use inputs
bounded away from zero (`|x| ≥ 0.1`).

## From one batch to training

Every loss here returns the *mean* over its batch and its gradient carries
the matching `1/N`, so the `dW = Xᵀ dY` a Dense layer computes is already the
mini-batch average of the per-example gradients. Changing the batch size
therefore changes the noise in each step, not its scale — the learning rate
does not need rescaling by hand. How those batch gradients become a training
run (shuffling, momentum, LR schedules, validation) is in
[minibatch.md](minibatch.md).
