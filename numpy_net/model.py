"""Sequential container with a minimal fit/predict loop, train/eval modes
and parameter snapshots (used by early stopping)."""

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

    def train(self, mode=True):
        """Put layers that behave differently at train/test time (Dropout)
        into training mode (``mode=True``) or eval mode. Returns self."""
        for layer in self.layers:
            if hasattr(layer, "training"):
                layer.training = mode
        return self

    def eval(self):
        return self.train(False)

    @property
    def training(self):
        return any(getattr(layer, "training", False) for layer in self.layers)

    def state_dict(self):
        """Deep copy of every parameter, keyed by (layer index, name)."""
        return {(i, k): v.copy() for i, layer in enumerate(self.layers)
                for k, v in layer.params.items()}

    def load_state_dict(self, state):
        """Copy parameters back in place (optimizer references stay valid)."""
        for (i, k), v in state.items():
            self.layers[i].params[k][...] = v

    def predict(self, x):
        """Forward pass in eval mode (dropout off); restores the previous mode."""
        was_training = self.training
        self.eval()
        try:
            return self.forward(np.asarray(x, dtype=float))
        finally:
            self.train(was_training)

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
        self.train()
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
