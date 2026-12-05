"""Mini-batch training utilities: splits, batching, metrics, LR schedules and
a train loop that tracks validation loss/accuracy per epoch."""

import time

import numpy as np


def train_val_split(x, y, val_size, rng=None):
    """Shuffle once and hold out ``val_size`` examples (int count or fraction in (0, 1))."""
    n = x.shape[0]
    if isinstance(val_size, float):
        if not 0.0 < val_size < 1.0:
            raise ValueError("fractional val_size must be in (0, 1)")
        val_size = int(round(n * val_size))
    if not 0 < val_size < n:
        raise ValueError(f"val_size must leave both splits non-empty (n={n})")
    rng = np.random.default_rng() if rng is None else rng
    idx = rng.permutation(n)
    val, tr = idx[:val_size], idx[val_size:]
    return (x[tr], y[tr]), (x[val], y[val])


def iterate_minibatches(x, y, batch_size, shuffle=True, rng=None, drop_last=False):
    """Yield ``(xb, yb)`` covering every example once per call (an epoch)."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    n = x.shape[0]
    if shuffle:
        rng = np.random.default_rng() if rng is None else rng
        idx = rng.permutation(n)
    else:
        idx = np.arange(n)
    stop = n - n % batch_size if drop_last else n
    for start in range(0, stop, batch_size):
        b = idx[start:start + batch_size]
        yield x[b], y[b]


def accuracy(logits, y):
    """Fraction of rows whose argmax equals the integer label (or one-hot argmax)."""
    y = np.asarray(y)
    if y.ndim == 2:
        y = y.argmax(axis=1)
    return float(np.mean(np.asarray(logits).argmax(axis=1) == y))


def evaluate(model, x, y, loss, batch_size=1000):
    """Mean loss and accuracy over a dataset, evaluated in batches (no updates).

    Runs in eval mode (dropout off) and restores the model's previous mode.
    The loss is the data loss only (no L2 penalty).
    """
    total_loss, correct, n = 0.0, 0, x.shape[0]
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        for xb, yb in iterate_minibatches(x, y, batch_size, shuffle=False):
            out = model.forward(xb)
            total_loss += loss.forward(out, yb) * len(xb)
            correct += accuracy(out, yb) * len(xb)
    finally:
        if hasattr(model, "train"):
            model.train(was_training)
    return total_loss / n, correct / n


def constant_lr(lr):
    return lambda epoch: lr


def step_decay(lr, factor=0.5, every=5):
    """lr * factor ** (epoch // every), epoch counted from 0."""
    if not 0.0 < factor <= 1.0 or every < 1:
        raise ValueError("need 0 < factor <= 1 and every >= 1")
    return lambda epoch: lr * factor ** (epoch // every)


def cosine_decay(lr, epochs, min_lr=0.0):
    """Cosine annealing from lr (epoch 0) towards min_lr at the final epoch."""
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    def schedule(epoch):
        t = epoch / max(epochs - 1, 1)
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + np.cos(np.pi * t))
    return schedule


def train(model, loss, optimizer, x, y, epochs, batch_size=128, val=None,
          schedule=None, rng=None, verbose=False, early_stopping=None):
    """Mini-batch SGD loop. Sets ``optimizer.lr = schedule(epoch)`` each epoch.

    Returns a history dict of per-epoch lists: ``lr``, ``train_loss`` (mean
    data loss over the epoch's batches, weighted by batch size, without the L2
    penalty), ``train_acc`` (running, measured on the batches as they were
    trained, i.e. with dropout active), ``val_loss``, ``val_acc`` (if
    ``val=(x_val, y_val)``, measured in eval mode) and ``time`` (seconds for
    the epoch).

    ``early_stopping``: an ``EarlyStopping`` instance (needs ``val``). Training
    stops once validation loss has not improved for ``patience`` epochs and the
    best weights are restored; ``hist["best_epoch"]`` (1-based) and
    ``hist["stopped_epoch"]`` record what happened.
    """
    if early_stopping is not None and val is None:
        raise ValueError("early_stopping needs a validation set (val=...)")
    rng = np.random.default_rng() if rng is None else rng
    hist = {k: [] for k in ("lr", "train_loss", "train_acc", "val_loss", "val_acc", "time")}
    n = x.shape[0]
    for epoch in range(epochs):
        if schedule is not None:
            optimizer.lr = schedule(epoch)
        if hasattr(model, "train"):
            model.train()
        t0 = time.perf_counter()
        total, correct = 0.0, 0.0
        for xb, yb in iterate_minibatches(x, y, batch_size, rng=rng):
            out = model.forward(xb)
            total += loss.forward(out, yb) * len(xb)
            correct += accuracy(out, yb) * len(xb)
            model.backward(loss.backward())
            optimizer.step()
        hist["lr"].append(optimizer.lr)
        hist["train_loss"].append(total / n)
        hist["train_acc"].append(correct / n)
        if val is not None:
            vl, va = evaluate(model, val[0], val[1], loss)
            hist["val_loss"].append(vl)
            hist["val_acc"].append(va)
        hist["time"].append(time.perf_counter() - t0)
        if verbose:
            msg = (f"epoch {epoch + 1:2d}/{epochs}  lr {optimizer.lr:.4f}  "
                   f"train loss {hist['train_loss'][-1]:.4f} acc {hist['train_acc'][-1]:.4f}")
            if val is not None:
                msg += f"  val loss {hist['val_loss'][-1]:.4f} acc {hist['val_acc'][-1]:.4f}"
            print(msg + f"  ({hist['time'][-1]:.1f}s)", flush=True)
        if early_stopping is not None and early_stopping.step(hist["val_loss"][-1], model):
            if verbose:
                print(f"early stop after epoch {epoch + 1}: val loss has not improved since "
                      f"epoch {early_stopping.best_epoch + 1}", flush=True)
            break
    if early_stopping is not None:
        early_stopping.restore(model)
        hist["best_epoch"] = early_stopping.best_epoch + 1
        hist["stopped_epoch"] = len(hist["train_loss"])
    return hist


def count_params(model):
    return int(sum(p.size for layer in model.layers for p in layer.params.values()))
