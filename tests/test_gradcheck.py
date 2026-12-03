import numpy as np
import pytest

from numpy_net import (
    Dense, MSELoss, ReLU, Sigmoid, SoftmaxCrossEntropy, Tanh,
    check_layer_grads, check_loss_grad, numerical_grad, rel_error,
)

TOL = 1e-7


def away_from_zero(rng, shape, margin=0.1):
    """Inputs bounded away from 0 so ReLU's kink can't break finite differences."""
    x = rng.standard_normal(shape)
    return np.where(np.abs(x) < margin, np.sign(x + 1e-12) * margin, x)


def test_numerical_grad_matches_known_function():
    x = np.array([1.0, -2.0, 3.0])
    g = numerical_grad(lambda: float(np.sum(x**3)), x)
    np.testing.assert_allclose(g, 3 * x**2, rtol=1e-8)


def test_rel_error_zero_for_identical():
    a = np.array([1.0, 2.0])
    assert rel_error(a, a) == 0.0


@pytest.mark.parametrize("init", ["he", "xavier"])
def test_dense_gradients(init):
    rng = np.random.default_rng(1)
    layer = Dense(5, 3, init=init, rng=rng)
    layer.params["b"] = rng.standard_normal(3)
    errs = check_layer_grads(layer, rng.standard_normal((4, 5)), rng=rng)
    assert set(errs) == {"x", "W", "b"}
    for name, e in errs.items():
        assert e < TOL, (name, e)


@pytest.mark.parametrize("act", [ReLU, Sigmoid, Tanh])
def test_activation_gradients(act):
    rng = np.random.default_rng(2)
    errs = check_layer_grads(act(), away_from_zero(rng, (6, 4)), rng=rng)
    assert errs["x"] < TOL, errs


def test_softmax_cross_entropy_gradient_int_labels():
    rng = np.random.default_rng(3)
    logits = rng.standard_normal((5, 4))
    labels = rng.integers(0, 4, size=5)
    assert check_loss_grad(SoftmaxCrossEntropy(), logits, labels) < TOL


def test_softmax_cross_entropy_gradient_one_hot():
    rng = np.random.default_rng(4)
    logits = rng.standard_normal((3, 6))
    y = np.eye(6)[rng.integers(0, 6, size=3)]
    assert check_loss_grad(SoftmaxCrossEntropy(), logits, y) < TOL


def test_mse_gradient():
    rng = np.random.default_rng(5)
    pred = rng.standard_normal((4, 2))
    target = rng.standard_normal((4, 2))
    assert check_loss_grad(MSELoss(), pred, target) < TOL


def test_full_network_gradient():
    """End-to-end: gradient of loss w.r.t. first-layer weights through a stack."""
    from numpy_net import Sequential

    rng = np.random.default_rng(6)
    model = Sequential([Dense(3, 5, rng=rng), Tanh(), Dense(5, 4, init="xavier", rng=rng)])
    x = rng.standard_normal((6, 3))
    y = rng.integers(0, 4, size=6)
    loss = SoftmaxCrossEntropy()

    loss.forward(model.forward(x), y)
    model.backward(loss.backward())
    W = model.layers[0].params["W"]
    analytic = model.layers[0].grads["W"].copy()
    numeric = numerical_grad(lambda: loss.forward(model.forward(x), y), W)
    assert rel_error(analytic, numeric) < TOL


class _BrokenDense(Dense):
    """Dense with a deliberately wrong weight gradient (scaled by 0.5)."""

    def backward(self, dout):
        dx = super().backward(dout)
        self.grads["W"] = self.grads["W"] * 0.5
        return dx


def test_gradcheck_catches_wrong_gradient():
    """The checker must fail loudly on a buggy backward, not just pass correct ones."""
    rng = np.random.default_rng(7)
    errs = check_layer_grads(_BrokenDense(4, 3, rng=rng), rng.standard_normal((5, 4)), rng=rng)
    assert errs["x"] < TOL
    assert errs["W"] > 1e-2


def test_backward_before_forward_raises():
    with pytest.raises(RuntimeError):
        Dense(2, 2, rng=np.random.default_rng(0)).backward(np.ones((1, 2)))
