"""L2 weight decay helpers and early stopping.

L2 adds ``(lam / 2) * sum ||W||^2`` over the weight matrices to the loss, so
its gradient is ``lam * W``. Biases are not decayed: they don't control how
sharply the function can vary with the input, and decaying them only adds a
pull towards zero output. See docs/regularisation.md.
"""

import numpy as np


def decayed_params(layers):
    """Yield ``(layer, name)`` for every parameter L2 applies to (weights named ``W``)."""
    for layer in layers:
        for name in layer.params:
            if name == "W":
                yield layer, name


def l2_penalty(layers, lam):
    """``(lam / 2) * sum ||W||_F^2`` over all weight matrices."""
    if lam == 0.0:
        return 0.0
    return 0.5 * lam * float(sum(np.sum(layer.params[n] ** 2) for layer, n in decayed_params(layers)))


def add_l2_grads(layers, lam):
    """Add ``lam * W`` to each weight gradient in place (call after backward())."""
    if lam == 0.0:
        return
    for layer, n in decayed_params(layers):
        layer.grads[n] = layer.grads[n] + lam * layer.params[n]


class EarlyStopping:
    """Stop when validation loss hasn't improved by more than ``min_delta``
    for ``patience`` consecutive epochs, keeping a copy of the best weights.

    Usage (``train`` does this for you)::

        es = EarlyStopping(patience=3)
        for epoch in ...:
            ...
            if es.step(val_loss, model):
                break
        es.restore(model)
    """

    def __init__(self, patience=3, min_delta=0.0):
        if patience < 1:
            raise ValueError("patience must be >= 1")
        if min_delta < 0:
            raise ValueError("min_delta must be >= 0")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.best_epoch = None  # 0-based
        self.best_state = None
        self.bad_epochs = 0
        self._epoch = -1

    def step(self, val_loss, model):
        """Record one epoch's validation loss. Returns True when training should stop."""
        self._epoch += 1
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.best_epoch = self._epoch
            self.best_state = model.state_dict()
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore(self, model):
        """Load the best weights seen so far back into ``model``."""
        if self.best_state is None:
            raise RuntimeError("no epoch recorded yet")
        model.load_state_dict(self.best_state)
