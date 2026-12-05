import numpy as np
import pytest

from numpy_net import (
    SGD, Dense, Dropout, EarlyStopping, ReLU, Sequential, SoftmaxCrossEntropy, Tanh,
    add_l2_grads, check_layer_grads, evaluate, l2_penalty, numerical_grad, rel_error, train,
)


def small_net(seed=0, p=None):
    rng = np.random.default_rng(seed)
    layers = [Dense(5, 7, rng=rng), Tanh()]
    if p is not None:
        layers.append(Dropout(p, rng=np.random.default_rng(seed + 100)))
    layers.append(Dense(7, 3, init="xavier", rng=rng))
    return Sequential(layers)


# --- L2 weight decay -------------------------------------------------------

def test_l2_penalty_value_and_skips_biases():
    model = small_net()
    for layer in model.layers:
        for b in [v for k, v in layer.params.items() if k == "b"]:
            b[...] = 100.0  # must not contribute
    lam = 0.3
    expected = 0.5 * lam * sum(np.sum(l.params["W"] ** 2) for l in model.layers if "W" in l.params)
    assert l2_penalty(model.layers, lam) == pytest.approx(expected)
    assert l2_penalty(model.layers, 0.0) == 0.0


def test_l2_gradient_check_full_objective():
    """Analytic grad of CE + (lam/2)||W||^2 (backward + add_l2_grads) matches
    finite differences of the same objective, for weights and biases."""
    rng = np.random.default_rng(1)
    model = small_net(1)
    loss = SoftmaxCrossEntropy()
    x = rng.standard_normal((6, 5))
    y = rng.integers(0, 3, size=6)
    lam = 0.1

    def objective():
        return loss.forward(model.forward(x), y) + l2_penalty(model.layers, lam)

    objective()
    model.backward(loss.backward())
    add_l2_grads(model.layers, lam)
    for layer in model.layers:
        for name, p in layer.params.items():
            analytic = layer.grads[name].copy()
            assert rel_error(analytic, numerical_grad(objective, p)) < 1e-7, name


def test_l2_gradient_is_lambda_w():
    model = small_net()
    for layer in model.layers:
        for k in layer.grads:
            layer.grads[k] = np.zeros_like(layer.params[k])
    add_l2_grads(model.layers, 0.25)
    dense = model.layers[0]
    np.testing.assert_allclose(dense.grads["W"], 0.25 * dense.params["W"])
    np.testing.assert_array_equal(dense.grads["b"], 0.0)


def test_sgd_weight_decay_shrinks_weights_with_zero_data_gradient():
    """With no data gradient and no momentum, coupled decay is W <- (1 - lr*lam) W."""
    model = small_net()
    dense = model.layers[0]
    w0, b0 = dense.params["W"].copy(), dense.params["b"].copy()
    for layer in model.layers:
        for k in layer.grads:
            layer.grads[k] = np.zeros_like(layer.params[k])
    SGD(model.layers, lr=0.1, weight_decay=0.5).step()
    np.testing.assert_allclose(dense.params["W"], (1 - 0.1 * 0.5) * w0)
    np.testing.assert_array_equal(dense.params["b"], b0)


def test_sgd_rejects_negative_weight_decay():
    with pytest.raises(ValueError):
        SGD([], lr=0.1, weight_decay=-1e-4)


# --- Dropout ---------------------------------------------------------------

def test_dropout_preserves_expectation():
    layer = Dropout(0.3, rng=np.random.default_rng(0))
    x = np.full((2000, 50), 2.0)
    out = layer.forward(x)
    kept = out != 0
    assert kept.mean() == pytest.approx(0.7, abs=0.01)
    np.testing.assert_allclose(out[kept], 2.0 / 0.7)  # survivors scaled by 1/(1-p)
    assert out.mean() == pytest.approx(2.0, rel=0.01)


def test_dropout_backward_applies_same_mask():
    layer = Dropout(0.5, rng=np.random.default_rng(3))
    x = np.random.default_rng(4).standard_normal((8, 10))
    out = layer.forward(x)
    dout = np.random.default_rng(5).standard_normal(out.shape)
    dx = layer.backward(dout)
    np.testing.assert_array_equal(dx == 0, out == 0)
    np.testing.assert_allclose(dx, dout * layer.mask)
    np.testing.assert_allclose(dx[out != 0], 2.0 * dout[out != 0])


def test_dropout_eval_is_identity():
    layer = Dropout(0.5)
    layer.training = False
    x = np.random.default_rng(0).standard_normal((4, 6))
    assert layer.forward(x) is x
    d = np.ones_like(x)
    assert layer.backward(d) is d


def test_dropout_p_zero_is_identity_and_rejects_bad_p():
    x = np.ones((3, 3))
    np.testing.assert_array_equal(Dropout(0.0).forward(x), x)
    for p in (-0.1, 1.0):
        with pytest.raises(ValueError):
            Dropout(p)


def test_dropout_gradcheck_with_frozen_mask():
    layer = Dropout(0.4, rng=np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((5, 6))
    layer.forward(x)
    layer.freeze_mask = True
    errors = check_layer_grads(layer, x)
    assert errors["x"] < 1e-7


def test_dropout_gradcheck_in_eval_mode():
    layer = Dropout(0.4)
    layer.training = False
    errors = check_layer_grads(layer, np.random.default_rng(1).standard_normal((5, 6)))
    assert errors["x"] < 1e-7


def test_network_gradcheck_through_frozen_dropout():
    rng = np.random.default_rng(2)
    model = small_net(2, p=0.5)
    drop = model.layers[2]
    loss = SoftmaxCrossEntropy()
    x = rng.standard_normal((6, 5))
    y = rng.integers(0, 3, size=6)
    model.forward(x)
    drop.freeze_mask = True

    def objective():
        return loss.forward(model.forward(x), y)

    objective()
    model.backward(loss.backward())
    for layer in (model.layers[0], model.layers[3]):
        for name, p in layer.params.items():
            assert rel_error(layer.grads[name].copy(), numerical_grad(objective, p)) < 1e-7


def test_sequential_train_eval_modes_and_predict_is_deterministic():
    model = small_net(0, p=0.5)
    x = np.random.default_rng(0).standard_normal((4, 5))
    assert model.training
    a, b = model.predict(x), model.predict(x)
    np.testing.assert_array_equal(a, b)
    assert model.training  # predict restored training mode
    model.eval()
    assert not model.layers[2].training
    np.testing.assert_array_equal(model.forward(x), a)
    model.train()
    assert model.layers[2].training


def test_evaluate_runs_in_eval_mode():
    model = small_net(0, p=0.9)
    x = np.random.default_rng(0).standard_normal((20, 5))
    y = np.zeros(20, dtype=int)
    l1, _ = evaluate(model, x, y, SoftmaxCrossEntropy())
    l2, _ = evaluate(model, x, y, SoftmaxCrossEntropy())
    assert l1 == l2
    assert model.training


# --- Early stopping --------------------------------------------------------

class FakeModel:
    """Minimal model whose 'weights' are a single number we can inspect."""

    def __init__(self):
        self.w = 0.0

    def state_dict(self):
        return {"w": self.w}

    def load_state_dict(self, s):
        self.w = s["w"]


def test_early_stopping_stops_after_patience_and_restores_best():
    es = EarlyStopping(patience=2)
    m = FakeModel()
    losses = [1.0, 0.5, 0.4, 0.45, 0.41, 0.3]
    stopped_at = None
    for epoch, vl in enumerate(losses):
        m.w = float(epoch)
        if es.step(vl, m):
            stopped_at = epoch
            break
    assert stopped_at == 4
    assert es.best_epoch == 2 and es.best_loss == 0.4
    es.restore(m)
    assert m.w == 2.0


def test_early_stopping_min_delta_and_validation():
    es = EarlyStopping(patience=1, min_delta=0.1)
    m = FakeModel()
    assert not es.step(1.0, m)
    assert es.step(0.95, m)  # improvement smaller than min_delta counts as no improvement
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)
    with pytest.raises(RuntimeError):
        EarlyStopping().restore(m)


def test_train_with_early_stopping_restores_best_epoch_weights():
    """Train on a tiny noisy set until val loss turns up; the restored model's
    val loss must equal the best recorded epoch's val loss."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((40, 5))
    y = rng.integers(0, 3, size=40)  # random labels: memorising them hurts val
    xv = rng.standard_normal((40, 5))
    yv = rng.integers(0, 3, size=40)
    model = Sequential([Dense(5, 64, rng=rng), ReLU(), Dense(64, 3, init="xavier", rng=rng)])
    loss = SoftmaxCrossEntropy()
    es = EarlyStopping(patience=3)
    hist = train(model, loss, SGD(model.layers, lr=0.2, momentum=0.9), x, y, epochs=200,
                 batch_size=8, val=(xv, yv), rng=rng, early_stopping=es)
    assert hist["stopped_epoch"] < 200
    assert hist["stopped_epoch"] == hist["best_epoch"] + 3
    best = hist["best_epoch"] - 1
    assert hist["val_loss"][best] == min(hist["val_loss"])
    vl, _ = evaluate(model, xv, yv, loss)
    assert vl == pytest.approx(hist["val_loss"][best], rel=1e-12)


def test_train_early_stopping_requires_val():
    model = small_net()
    with pytest.raises(ValueError):
        train(model, SoftmaxCrossEntropy(), SGD(model.layers, lr=0.1), np.zeros((4, 5)),
              np.zeros(4, dtype=int), epochs=1, early_stopping=EarlyStopping())


def _decoupled_sgd_run(w0, grads, lr, lam, momentum):
    """Reference decoupled decay: v <- mu v - lr g; W <- W + v - lr lam W."""
    w, v = w0.copy(), np.zeros_like(w0)
    for g in grads:
        v = momentum * v - lr * g
        w = w + v - lr * lam * w
    return w


def _coupled_sgd_run(w0, grads, lr, lam, momentum):
    layer = Dense(w0.shape[0], w0.shape[1], rng=np.random.default_rng(0))
    layer.params["W"][...] = w0
    opt = SGD([layer], lr=lr, momentum=momentum, weight_decay=lam)
    for g in grads:
        layer.grads["W"] = g.copy()
        layer.grads["b"] = np.zeros_like(layer.params["b"])
        opt.step()
    return layer.params["W"]


def test_coupled_equals_decoupled_without_momentum_but_not_with_it():
    """docs/regularisation.md: for plain SGD both forms are W <- (1 - lr lam) W - lr g;
    with momentum the coupled decay also flows through the velocity and differs."""
    rng = np.random.default_rng(0)
    w0 = rng.standard_normal((4, 3))
    grads = [rng.standard_normal((4, 3)) for _ in range(10)]
    lr, lam = 0.1, 0.05
    np.testing.assert_allclose(_coupled_sgd_run(w0, grads, lr, lam, 0.0),
                               _decoupled_sgd_run(w0, grads, lr, lam, 0.0), rtol=1e-12)
    coupled = _coupled_sgd_run(w0, grads, lr, lam, 0.9)
    decoupled = _decoupled_sgd_run(w0, grads, lr, lam, 0.9)
    assert not np.allclose(coupled, decoupled)
    # momentum amplifies coupled decay: with zero data gradient the weights shrink more
    zeros = [np.zeros_like(w0)] * 10
    assert (np.linalg.norm(_coupled_sgd_run(w0, zeros, lr, lam, 0.9))
            < np.linalg.norm(_decoupled_sgd_run(w0, zeros, lr, lam, 0.9)))
