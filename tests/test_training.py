import numpy as np
import pytest

from numpy_net import SGD, Dense, MSELoss, ReLU, Sequential, Sigmoid, SoftmaxCrossEntropy, Tanh

X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y_XOR = np.array([0, 1, 1, 0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_learns_xor_softmax(seed):
    rng = np.random.default_rng(seed)
    model = Sequential([Dense(2, 8, rng=rng), Tanh(), Dense(8, 2, init="xavier", rng=rng)])
    loss = SoftmaxCrossEntropy()
    hist = model.fit(X_XOR, Y_XOR, loss, SGD(model.layers, lr=0.5, momentum=0.9),
                     epochs=500, rng=rng)
    assert hist[-1] < 0.05
    assert (model.predict(X_XOR).argmax(axis=1) == Y_XOR).all()


def test_learns_xor_mse_sigmoid():
    rng = np.random.default_rng(0)
    model = Sequential([Dense(2, 8, rng=rng), ReLU(), Dense(8, 1, init="xavier", rng=rng), Sigmoid()])
    hist = model.fit(X_XOR, Y_XOR, MSELoss(), SGD(model.layers, lr=0.5, momentum=0.9),
                     epochs=1000, rng=rng)
    assert hist[-1] < 0.01
    assert ((model.predict(X_XOR)[:, 0] > 0.5) == Y_XOR).all()


def test_minibatch_fit_reduces_loss():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((200, 3))
    y = (x @ np.array([1.0, -2.0, 0.5]) > 0).astype(int)
    model = Sequential([Dense(3, 2, init="xavier", rng=rng)])
    hist = model.fit(x, y, SoftmaxCrossEntropy(), SGD(model.layers, lr=0.1),
                     epochs=20, batch_size=32, rng=rng)
    assert hist[-1] < hist[0]


def test_sgd_plain_step():
    layer = Dense(1, 1, rng=np.random.default_rng(0))
    layer.params["W"][:] = 1.0
    layer.grads["W"][:] = 2.0
    layer.grads["b"][:] = -1.0
    SGD([layer], lr=0.1).step()
    np.testing.assert_allclose(layer.params["W"], [[0.8]])
    np.testing.assert_allclose(layer.params["b"], [0.1])


def test_sgd_momentum_accumulates():
    layer = Dense(1, 1, rng=np.random.default_rng(0))
    layer.params["W"][:] = 0.0
    opt = SGD([layer], lr=1.0, momentum=0.5)
    layer.grads["W"][:] = 1.0
    opt.step()  # v = -1, W = -1
    opt.step()  # v = -1.5, W = -2.5
    np.testing.assert_allclose(layer.params["W"], [[-2.5]])


def test_init_scales():
    from numpy_net import he_normal, xavier_uniform

    rng = np.random.default_rng(0)
    w = he_normal(1000, 500, rng)
    assert abs(w.std() - np.sqrt(2 / 1000)) < 2e-3
    w = xavier_uniform(300, 200, rng)
    assert np.abs(w).max() <= np.sqrt(6 / 500)
    np.testing.assert_allclose(w.var(), 2 / 500, rtol=0.05)


def test_bad_args():
    with pytest.raises(ValueError):
        Dense(2, 2, init="nope")
    with pytest.raises(ValueError):
        SGD([], lr=0.0)
    with pytest.raises(ValueError):
        SGD([], lr=0.1, momentum=1.0)
