"""Losses. forward(pred, target) returns a scalar mean loss; backward()
returns dL/dpred for the same batch."""

import numpy as np


def softmax(z):
    """Row-wise softmax, shifted by the row max so exp never overflows."""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


class SoftmaxCrossEntropy:
    """Softmax + cross-entropy fused, taking raw logits.

    targets may be integer class labels of shape (N,) or one-hot (N, C).
    Gradient w.r.t. logits is (softmax(z) - y) / N.
    """

    def forward(self, logits, targets):
        n, c = logits.shape
        targets = np.asarray(targets)
        if targets.ndim == 1:
            y = np.zeros((n, c))
            y[np.arange(n), targets.astype(int)] = 1.0
        else:
            y = targets.astype(float)
        logp = _log_softmax(logits)
        self._p = np.exp(logp)
        self._y = y
        return float(-(y * logp).sum() / n)

    def backward(self):
        return (self._p - self._y) / self._y.shape[0]


class MSELoss:
    """Mean squared error averaged over all elements."""

    def forward(self, pred, target):
        target = np.asarray(target, dtype=float).reshape(pred.shape)
        self._diff = pred - target
        return float(np.mean(self._diff**2))

    def backward(self):
        return 2.0 * self._diff / self._diff.size
