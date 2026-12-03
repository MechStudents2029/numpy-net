"""Print finite-difference relative errors for every layer and loss.

Run: python examples/gradcheck_report.py
"""

import numpy as np

from numpy_net import (
    Dense, MSELoss, ReLU, Sigmoid, SoftmaxCrossEntropy, Tanh,
    check_layer_grads, check_loss_grad,
)


def main():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 5))
    x = np.where(np.abs(x) < 0.1, 0.1, x)  # keep away from ReLU's kink
    rows = []
    dense = Dense(5, 3, rng=rng)
    dense.params["b"] = rng.standard_normal(3)
    for name, err in check_layer_grads(dense, x, rng=rng).items():
        rows.append((f"Dense d{name}", err))
    for act in (ReLU, Sigmoid, Tanh):
        rows.append((f"{act.__name__} dx", check_layer_grads(act(), x, rng=rng)["x"]))
    logits = rng.standard_normal((4, 3))
    rows.append(("SoftmaxCrossEntropy dlogits",
                 check_loss_grad(SoftmaxCrossEntropy(), logits, rng.integers(0, 3, 4))))
    rows.append(("MSELoss dpred", check_loss_grad(MSELoss(), logits, rng.standard_normal((4, 3)))))
    for name, err in rows:
        print(f"{name:28s} {err:.2e}")


if __name__ == "__main__":
    main()
