# Regularisation: L2 weight decay, dropout, early stopping

Day 2's MNIST MLPs reach ~100% training accuracy while validation loss
bottoms out around epoch 10 and then creeps up: the network is fitting noise
in the 55k training images. This note derives the three regularisers in
`numpy_net` and how each one is implemented and tested. Measured effects are
in the README.

Notation: `L_data(θ)` is the mean softmax cross-entropy over a mini-batch,
`W_l` the weight matrix of dense layer `l`, `η` the learning rate, `μ` the
momentum coefficient.

## 1. L2 weight decay

### Penalty and gradient

Add a penalty on the squared Frobenius norm of every weight matrix:

    L(θ) = L_data(θ) + (λ/2) Σ_l ||W_l||²_F,     ||W||²_F = Σ_ij W_ij²

Differentiate one entry:

    ∂/∂W_ij [ (λ/2) Σ_ab W_ab² ] = (λ/2) · 2 W_ij = λ W_ij

so the penalty's gradient is simply `λ W` — it is added to whatever
backprop produced for the data term:

    ∇_W L = ∇_W L_data + λ W

The `1/2` is there only to cancel the 2. Biases are **not** penalised
(`decayed_params` selects parameters named `W`): a bias shifts a unit's
output but doesn't make the function more sensitive to its input, and
penalising it would only pull outputs towards zero.

### Why "weight decay"

Plug the gradient into plain SGD:

    W ← W − η (∇L_data + λ W) = (1 − ηλ) W − η ∇L_data

Every step first shrinks the weights by the factor `(1 − ηλ)` and then
takes the usual data step. Weights the data doesn't keep pushing up decay
geometrically towards 0. Small weights keep a ReLU net close to linear over
the input range and bound how fast its output can change (the Lipschitz
constant of the net is at most the product of the layers' spectral norms),
which is the usual informal argument for why it generalises better.

A Bayesian reading: minimising `L_data + (λ/2)||W||²` is MAP estimation with
a Gaussian prior `W_ij ~ N(0, 1/λ)` (up to the 1/n scaling of the mean
loss).

### Coupled vs decoupled

`SGD(weight_decay=λ)` is **coupled**: `λW` is added to the gradient before
the momentum update.

    g ← ∇L_data + λ W
    v ← μ v − η g
    W ← W + v

This is exactly gradient descent with momentum on the penalised loss `L`.
The decay term passes through the velocity, so its effective strength is
amplified like any consistent gradient, by up to `1/(1 − μ)` (10x at
μ = 0.9).

**Decoupled** weight decay (Loshchilov & Hutter, "Decoupled Weight Decay
Regularization", the "W" in AdamW) applies the shrink outside the
gradient/momentum path:

    v ← μ v − η ∇L_data
    W ← W + v − η λ W

- For plain SGD (μ = 0) the two are identical: both are
  `W ← (1 − ηλ) W − η ∇L_data`.
- With momentum they differ only by how the decay is smoothed over time;
  coupled with coefficient `λ` behaves roughly like decoupled with `λ/(1−μ)`
  when the weights change slowly.
- With adaptive optimisers (Adam, RMSProp) they genuinely differ: coupled L2
  gets divided by the per-parameter `√v̂`, so weights with large historical
  gradients are barely regularised. That is why AdamW decouples it. This
  library only has SGD so far, so it implements the coupled form, which keeps
  "the gradient of the loss" literally true and gradient-checkable.

### Tests

- `test_l2_gradient_check_full_objective`: finite differences of
  `CE + l2_penalty` agree with `backward() + add_l2_grads()` to `< 1e-7`
  relative error, for every weight and bias.
- `test_l2_gradient_is_lambda_w`: with zero data gradient the weight gradient
  is exactly `λW` and the bias gradient stays 0.
- `test_sgd_weight_decay_shrinks_weights_with_zero_data_gradient`: one SGD
  step gives `W ← (1 − ηλ) W`.

## 2. Dropout (inverted)

### Forward

During training each activation `h_i` is kept independently with
probability `q = 1 − p` and zeroed otherwise. With a Bernoulli mask
`m_i ~ Bernoulli(q)`:

    y_i = h_i · m_i / q

### Why scale by 1/(1 − p)

    E[y_i] = h_i · E[m_i] / q = h_i · q / q = h_i

The expected output equals the input, so the next layer sees activations
with the same mean at train and test time. At test time dropout is simply
switched off (`y = h`) — no rescaling of weights is needed. This is the
"inverted" variant; the original paper instead left training activations
unscaled and multiplied the weights by `q` at test time, which is equivalent
for the next layer's pre-activations in expectation but couples inference
code to the training hyperparameter.

Variance per unit is `Var[y_i] = h_i² (1 − q)/q = h_i² p/(1 − p)`, i.e.
dropout injects multiplicative noise; the network can't rely on any single
hidden unit and has to spread information out (the "ensemble of thinned
networks" view: training samples one of `2^H` sub-networks per step, test
time approximates their geometric-mean prediction).

### Backward

For a fixed mask the layer is linear and diagonal: `∂y_i/∂h_j = δ_ij m_i/q`.
So

    dh = dy ⊙ m / q

— the same scaled mask, reused from the forward pass. `Dropout` stores
`mask = m / q` and multiplies by it in `backward`.

### Gradient checking a random layer

Finite differences evaluate the forward pass many times; with a fresh mask
each time the "function" changes between evaluations and the check is
meaningless. Two ways to make it deterministic, both tested:

- **eval mode** (`layer.training = False` / `model.eval()`): the layer is
  the identity, gradient `dh = dy`.
- **frozen mask** (`layer.freeze_mask = True` after one forward pass): later
  forwards with the same input shape reuse the stored mask, so the layer is a
  fixed linear map. `test_network_gradcheck_through_frozen_dropout` checks a
  whole Dense–Tanh–Dropout–Dense net this way.

Other tests: the empirical mean over 100k units stays within 1% of the input
and survivors equal `x/(1 − p)`; the backward gradient is zero exactly where
the forward output was dropped; eval mode returns the input object itself.

### Train vs eval mode in the library

`Sequential.train()` / `.eval()` flip `training` on every layer that has
one. `evaluate()` and `Sequential.predict()` always run in eval mode and
restore the previous mode, so validation/test numbers are never computed with
dropout on. `train()` puts the model back in training mode at the start of
every epoch. Consequence for reading logs: the per-epoch **train** accuracy
/ loss in the history is measured on the noisy, dropped-out network and
understates the clean network's fit; `examples/train_mnist.py` therefore
also evaluates the final weights on the training set in eval mode to report
the train–validation gap.

## 3. Early stopping

Keep a held-out validation set, record its loss after every epoch, and stop
when it has not improved by more than `min_delta` for `patience` epochs;
then restore the weights from the best epoch (`EarlyStopping`, used through
`train(..., early_stopping=EarlyStopping(patience=3))`). The test set is
still touched once, after restoring.

### Why it regularises

Early stopping limits how far the parameters can travel from their
initialisation. For a quadratic approximation of the loss around its
minimum `θ*` with Hessian `H = Q Λ Qᵀ`, gradient descent from `θ_0 = 0` with
step `η` gives, after `t` steps, in the eigenbasis:

    θ_t,i = [1 − (1 − η λ_i)^t] θ*_i

and L2 regularisation with strength `α` gives

    θ_α,i = [λ_i / (λ_i + α)] θ*_i

Both shrink the components along low-curvature directions (small `λ_i`,
which the data constrains least) and keep the high-curvature ones. Matching
the two shrink factors gives roughly `α ≈ 1/(η t)`: training for fewer steps
acts like a stronger L2 penalty (Goodfellow, Bengio & Courville, *Deep
Learning*, §7.8). Early stopping picks `t` on the validation set, i.e. it
tunes the effective regularisation strength for free, at the cost of
reserving data for validation.

### Interaction with the LR schedule

`train_mnist.py` anneals the learning rate with a cosine schedule planned
for `--epochs`. If early stopping fires at epoch `k < epochs`, the run ends
with the learning rate still at `cosine(k)`, not at 0, so the final low-LR
"polish" epochs never happen. That is part of what the README results show.

### Tests

- `test_early_stopping_stops_after_patience_and_restores_best`: on a scripted
  loss sequence it stops exactly `patience` epochs after the best one and
  restores that epoch's weights.
- `test_train_with_early_stopping_restores_best_epoch_weights`: a small net
  memorising random labels; after `train` returns, the model's validation
  loss equals the minimum in the history to 1e-12 and
  `stopped_epoch == best_epoch + patience`.

## 4. Checking the theory against the MNIST runs

Numbers from the README's Day 3 tables (784-256-128-10, 20 epochs, cosine LR
from 0.1, seed 0 unless stated):

- **L2 trades training fit for validation loss, as the shrink factor
  predicts.** The penalty stops the weights from growing to fit every example:
  final eval-mode training loss is 0.0114 with λ = 5e-4 vs 0.0005 without,
  while validation loss ends at 0.0643 vs 0.0967. Over seeds 0–2 the
  validation-loss minimum moves from epochs 7–10 to 17–19 — with the penalty
  the net is still improving on held-out data when the LR runs out.
- **Dropout's train/eval asymmetry is visible in the logs.** The dropout-0.2
  run's last-epoch running train loss (dropout on) is 0.0167, but evaluated in
  eval mode the same weights reach 99.93% training accuracy and 0.0038 loss —
  which is why `train_mnist.py` reports the eval-mode figure for the gap.
- **Early stopping interacts with the schedule.** With patience 3 the plain
  run stopped after epoch 10 and restored epoch 7, where the cosine schedule
  still had lr ≈ 0.077 (and 0.054 at the stop). The implicit-L2 view says
  fewer steps = stronger regularisation, but here the restored weights also
  missed the low-LR annealing phase, and test accuracy came out lower
  (98.09% vs 98.25%) than simply training for all 20 epochs. Early stopping
  is most useful when the schedule doesn't depend on a fixed epoch budget, or
  combined with other regularisers (dropout + L2 + early stopping stopped at 17,
  restored 14 at lr ≈ 0.023, and matched the full run's 98.36%).
