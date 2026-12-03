import numpy as np

from numpy_net import MSELoss, Sigmoid, SoftmaxCrossEntropy, softmax


def test_softmax_rows_sum_to_one():
    z = np.random.default_rng(0).standard_normal((4, 7))
    np.testing.assert_allclose(softmax(z).sum(axis=1), 1.0)


def test_softmax_stable_with_huge_logits():
    z = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, 0.0, 1e6]])
    p = softmax(z)
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p[0], softmax(np.array([[0.0, 1.0, 2.0]]))[0])
    np.testing.assert_allclose(p[1], [0.0, 0.0, 1.0])


def test_cross_entropy_stable_with_huge_logits():
    loss = SoftmaxCrossEntropy()
    logits = np.array([[1e4, 0.0, -1e4], [0.0, 1e4, 0.0]])
    # Confident & correct row -> ~0 loss; confident & wrong row -> ~1e4 loss.
    val = loss.forward(logits, np.array([0, 0]))
    assert np.isfinite(val)
    np.testing.assert_allclose(val, 1e4 / 2, rtol=1e-6)
    assert np.all(np.isfinite(loss.backward()))


def test_cross_entropy_gradient_is_p_minus_y():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((3, 5))
    labels = np.array([0, 4, 2])
    loss = SoftmaxCrossEntropy()
    loss.forward(z, labels)
    expected = (softmax(z) - np.eye(5)[labels]) / 3
    np.testing.assert_allclose(loss.backward(), expected)


def test_cross_entropy_uniform_logits_is_log_c():
    loss = SoftmaxCrossEntropy()
    np.testing.assert_allclose(loss.forward(np.zeros((2, 10)), np.array([3, 7])), np.log(10))


def test_mse_value():
    loss = MSELoss()
    assert loss.forward(np.array([[1.0], [3.0]]), np.array([0.0, 1.0])) == 2.5


def test_sigmoid_stable_extremes():
    s = Sigmoid().forward(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(s, [0.0, 0.5, 1.0])
