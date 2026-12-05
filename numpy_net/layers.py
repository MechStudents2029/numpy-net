"""Layers. Each layer caches what it needs in forward() and returns dL/dx
from backward(dout), storing parameter gradients in self.grads."""

import numpy as np

from .init import INITIALIZERS


class Layer:
    def __init__(self):
        self.params = {}
        self.grads = {}

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)


class Dense(Layer):
    """Fully connected layer: y = x @ W + b, with x of shape (N, in)."""

    def __init__(self, in_features, out_features, init="he", rng=None):
        super().__init__()
        if init not in INITIALIZERS:
            raise ValueError(f"unknown init {init!r}; choose from {sorted(INITIALIZERS)}")
        rng = np.random.default_rng() if rng is None else rng
        self.params["W"] = INITIALIZERS[init](in_features, out_features, rng)
        self.params["b"] = np.zeros(out_features)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.grads["b"] = np.zeros_like(self.params["b"])
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        if self._x is None:
            raise RuntimeError("backward() called before forward()")
        self.grads["W"] = self._x.T @ dout
        self.grads["b"] = dout.sum(axis=0)
        return dout @ self.params["W"].T


class Dropout(Layer):
    """Inverted dropout.

    In training mode each activation is zeroed with probability ``p`` and the
    survivors are scaled by ``1 / (1 - p)``, so ``E[out] = x`` and nothing has
    to change at test time. In eval mode (``layer.training = False``) the
    layer is the identity. ``backward`` multiplies by the same mask that was
    used in ``forward``.

    For gradient checking set ``freeze_mask = True`` after one forward pass:
    later forwards with the same input shape reuse the stored mask, so the
    layer is a fixed linear map and finite differences are well defined.
    """

    def __init__(self, p=0.5, rng=None):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout p must be in [0, 1)")
        self.p = p
        self.rng = np.random.default_rng() if rng is None else rng
        self.training = True
        self.freeze_mask = False
        self.mask = None

    def forward(self, x):
        if not self.training or self.p == 0.0:
            self.mask = None
            return x
        reuse = self.freeze_mask and self.mask is not None and self.mask.shape == x.shape
        if not reuse:
            keep = self.rng.random(x.shape) >= self.p
            self.mask = keep / (1.0 - self.p)
        return x * self.mask

    def backward(self, dout):
        if self.mask is None:
            return dout
        return dout * self.mask
