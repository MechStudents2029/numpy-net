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
