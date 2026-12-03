"""Sequential container with a minimal fit/predict loop."""

import numpy as np

from .optim import SGD


class Sequential:
    def __init__(self, layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def predict(self, x):
        return self.forward(np.asarray(x, dtype=float))

    def fit(self, x, y, loss, optimizer=None, epochs=100, batch_size=None,
            shuffle=True, rng=None, verbose=False):
        """Train with mini-batch gradient descent. Returns per-epoch mean loss."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        n = x.shape[0]
        batch_size = n if batch_size is None else batch_size
        optimizer = optimizer or SGD(self.layers, lr=0.1)
        rng = np.random.default_rng() if rng is None else rng
        history = []
        for epoch in range(epochs):
            idx = rng.permutation(n) if shuffle else np.arange(n)
            total = 0.0
            for start in range(0, n, batch_size):
                b = idx[start:start + batch_size]
                out = self.forward(x[b])
                total += loss.forward(out, y[b]) * len(b)
                self.backward(loss.backward())
                optimizer.step()
            history.append(total / n)
            if verbose:
                print(f"epoch {epoch + 1}/{epochs} loss {history[-1]:.6f}")
        return history
