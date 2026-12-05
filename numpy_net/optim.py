"""Optimisers."""

import numpy as np

from .regularization import add_l2_grads


class SGD:
    """Stochastic gradient descent with optional (heavy-ball) momentum and
    coupled L2 weight decay.

        g <- g + weight_decay * W        (weights only, not biases)
        v <- momentum * v - lr * g
        p <- p + v

    The decay term goes through the gradient (and therefore the momentum
    buffer), which is exactly gradient descent on loss + (wd/2)||W||^2. For
    plain SGD that equals "decoupled" decay p <- p - lr*wd*p; with momentum
    or adaptive optimisers the two differ (docs/regularisation.md).
    """

    def __init__(self, layers, lr=0.01, momentum=0.0, weight_decay=0.0):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        self.layers = list(layers)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._velocity = {}

    def step(self):
        add_l2_grads(self.layers, self.weight_decay)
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
