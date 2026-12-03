"""Optimisers."""

import numpy as np


class SGD:
    """Stochastic gradient descent with optional (heavy-ball) momentum.

        v <- momentum * v - lr * g
        p <- p + v
    """

    def __init__(self, layers, lr=0.01, momentum=0.0):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.layers = list(layers)
        self.lr = lr
        self.momentum = momentum
        self._velocity = {}

    def step(self):
        for i, layer in enumerate(self.layers):
            for name, p in layer.params.items():
                g = layer.grads[name]
                if self.momentum:
                    key = (i, name)
                    v = self._velocity.get(key)
                    if v is None:
                        v = np.zeros_like(p)
                    v = self.momentum * v - self.lr * g
                    self._velocity[key] = v
                    p += v
                else:
                    p -= self.lr * g
