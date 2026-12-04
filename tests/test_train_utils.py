import numpy as np
import pytest

from numpy_net import (
    SGD, Dense, ReLU, Sequential, SoftmaxCrossEntropy, accuracy, cosine_decay, count_params,
    evaluate, iterate_minibatches, step_decay, train, train_val_split,
)


def test_train_val_split_partitions():
    x = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    (xt, yt), (xv, yv) = train_val_split(x, y, 3, rng=np.random.default_rng(0))
    assert len(yt) == 7 and len(yv) == 3
    assert sorted(np.concatenate([yt, yv]).tolist()) == list(range(10))
    np.testing.assert_array_equal(xt[:, 0], 2 * yt)  # rows stay paired with labels
    (_, yt2), (_, yv2) = train_val_split(x, y, 0.2, rng=np.random.default_rng(0))
    assert len(yv2) == 2


@pytest.mark.parametrize("val_size", [0, 10, 0.0, 1.0])
def test_train_val_split_rejects_empty_split(val_size):
    with pytest.raises(ValueError):
        train_val_split(np.zeros((10, 1)), np.zeros(10), val_size)


def test_minibatches_cover_each_example_once():
    x = np.arange(10)[:, None]
    y = np.arange(10)
    batches = list(iterate_minibatches(x, y, 4, rng=np.random.default_rng(0)))
    assert [len(b[1]) for b in batches] == [4, 4, 2]
    seen = np.concatenate([b[1] for b in batches])
    assert sorted(seen.tolist()) == list(range(10))
    assert seen.tolist() != list(range(10))  # actually shuffled
    for xb, yb in batches:
        np.testing.assert_array_equal(xb[:, 0], yb)


def test_minibatches_no_shuffle_and_drop_last():
    x, y = np.zeros((10, 1)), np.arange(10)
    batches = [yb.tolist() for _, yb in iterate_minibatches(x, y, 4, shuffle=False, drop_last=True)]
    assert batches == [[0, 1, 2, 3], [4, 5, 6, 7]]
    with pytest.raises(ValueError):
        next(iterate_minibatches(x, y, 0))


def test_accuracy_int_and_onehot():
    logits = np.array([[2.0, 1.0], [0.0, 3.0], [5.0, -1.0], [0.1, 0.2]])
    y = np.array([0, 1, 1, 1])
    assert accuracy(logits, y) == 0.75
    assert accuracy(logits, np.eye(2)[y]) == 0.75


def test_schedules():
    s = step_decay(0.1, factor=0.5, every=2)
    np.testing.assert_allclose([s(e) for e in range(5)], [0.1, 0.1, 0.05, 0.05, 0.025])
    c = cosine_decay(0.1, epochs=5, min_lr=0.01)
    assert c(0) == pytest.approx(0.1) and c(4) == pytest.approx(0.01)
    assert c(2) == pytest.approx(0.055)
    vals = [c(e) for e in range(5)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    with pytest.raises(ValueError):
        step_decay(0.1, factor=0.0)
    with pytest.raises(ValueError):
        cosine_decay(0.1, epochs=0)


def blobs(rng, n=300):
    centers = np.array([[0.0, 3.0], [3.0, 0.0], [-3.0, -3.0]])
    y = rng.integers(0, 3, n)
    return centers[y] + rng.standard_normal((n, 2)), y


def test_train_loop_learns_and_records_history():
    rng = np.random.default_rng(0)
    x, y = blobs(rng)
    (xt, yt), val = train_val_split(x, y, 60, rng=rng)
    model = Sequential([Dense(2, 16, rng=rng), ReLU(), Dense(16, 3, init="xavier", rng=rng)])
    opt = SGD(model.layers, lr=0.1, momentum=0.9)
    hist = train(model, SoftmaxCrossEntropy(), opt, xt, yt, epochs=8, batch_size=32, val=val,
                 schedule=step_decay(0.1, 0.5, 4), rng=rng)
    assert all(len(v) == 8 for v in hist.values())
    assert hist["lr"] == pytest.approx([0.1] * 4 + [0.05] * 4)
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert hist["val_acc"][-1] > 0.9
    vl, va = evaluate(model, *val, SoftmaxCrossEntropy(), batch_size=7)
    assert va == pytest.approx(hist["val_acc"][-1]) and vl == pytest.approx(hist["val_loss"][-1])


def test_evaluate_batch_size_invariant():
    rng = np.random.default_rng(1)
    x, y = blobs(rng, 50)
    model = Sequential([Dense(2, 3, rng=rng)])
    a = evaluate(model, x, y, SoftmaxCrossEntropy(), batch_size=50)
    b = evaluate(model, x, y, SoftmaxCrossEntropy(), batch_size=7)
    np.testing.assert_allclose(a, b)


def test_count_params():
    model = Sequential([Dense(784, 128), ReLU(), Dense(128, 10)])
    assert count_params(model) == 784 * 128 + 128 + 128 * 10 + 10
