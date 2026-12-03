"""Finite-difference gradient checking.

Central differences:  df/dx_i ~ (f(x + eps e_i) - f(x - eps e_i)) / (2 eps)
have O(eps^2) truncation error (vs O(eps) for forward differences).
Relative error: |a - n| / max(|a| + |n|, tiny), taken as the max over entries.
"""

import numpy as np


def rel_error(a, b, tiny=1e-12):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), tiny)))


def numerical_grad(f, x, eps=1e-5):
    """Numerical gradient of scalar f() w.r.t. array x, perturbed in place."""
    grad = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        grad[i] = (fp - fm) / (2.0 * eps)
        it.iternext()
    return grad


def check_layer_grads(layer, x, rng=None, eps=1e-5):
    """Compare analytic vs numerical grads for a layer's input and params.

    Uses the scalar objective L = sum(layer(x) * R) for a fixed random R,
    so dL/dout = R. Returns {name: relative error}.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    x = np.array(x, dtype=float)
    out = layer.forward(x)
    r = rng.standard_normal(out.shape)

    def f():
        return float(np.sum(layer.forward(x) * r))

    layer.forward(x)
    dx = layer.backward(r)
    analytic = {"x": dx, **{k: v.copy() for k, v in layer.grads.items()}}

    errors = {"x": rel_error(analytic["x"], numerical_grad(f, x, eps))}
    for name, p in layer.params.items():
        errors[name] = rel_error(analytic[name], numerical_grad(f, p, eps))
    return errors


def check_loss_grad(loss, pred, target, eps=1e-5):
    """Relative error between loss.backward() and the numerical gradient."""
    pred = np.array(pred, dtype=float)
    loss.forward(pred, target)
    analytic = loss.backward()

    def f():
        return loss.forward(pred, target)

    return rel_error(analytic, numerical_grad(f, pred, eps))
