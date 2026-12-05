"""Train an MLP (or a softmax-regression baseline) on MNIST with mini-batch
SGD + momentum, holding out a validation split from the training set, then
report test accuracy measured once on the official 10k test set.

Run:
    python examples/train_mnist.py                      # 784-128-10 ReLU MLP
    python examples/train_mnist.py --hidden 256 128     # 784-256-128-10
    python examples/train_mnist.py --hidden             # softmax regression (784-10)
    python examples/train_mnist.py --hidden 256 128 --dropout 0.2 --weight-decay 1e-4 \
        --early-stopping 3                              # regularised (Day 3)

The first run downloads ~11 MB to ./data (or $NUMPY_NET_DATA).
"""

import argparse
import json
import platform
import time

import numpy as np

from numpy_net import (
    SGD, Dense, Dropout, EarlyStopping, ReLU, Sequential, SoftmaxCrossEntropy, cosine_decay,
    count_params, evaluate, l2_penalty, load_mnist, train, train_val_split,
)


def build_mlp(sizes, rng, dropout=0.0):
    """Dense/ReLU stack; with ``dropout > 0`` a Dropout layer follows every hidden ReLU."""
    layers = []
    for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = i == len(sizes) - 2
        layers.append(Dense(fan_in, fan_out, init="xavier" if last else "he", rng=rng))
        if not last:
            layers.append(ReLU())
            if dropout > 0:
                layers.append(Dropout(dropout, rng=rng))
    return Sequential(layers)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hidden", type=int, nargs="*", default=[128],
                   help="hidden layer widths; pass no values for softmax regression")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="coupled L2 coefficient lambda (adds lambda*W to weight gradients)")
    p.add_argument("--dropout", type=float, default=0.0,
                   help="inverted-dropout drop probability after each hidden layer")
    p.add_argument("--early-stopping", type=int, default=0, metavar="PATIENCE",
                   help="stop when val loss hasn't improved for PATIENCE epochs and restore "
                        "the best weights (0 = off)")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--json", default=None, help="write the full history + results here")
    args = p.parse_args(argv)

    (x_train, y_train), (x_test, y_test) = load_mnist(args.data_dir)
    rng = np.random.default_rng(args.seed)
    (x_tr, y_tr), (x_val, y_val) = train_val_split(x_train, y_train, args.val_size, rng=rng)

    sizes = [784, *args.hidden, 10]
    model = build_mlp(sizes, rng, dropout=args.dropout)
    loss = SoftmaxCrossEntropy()
    opt = SGD(model.layers, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    es = EarlyStopping(patience=args.early_stopping) if args.early_stopping > 0 else None
    name = "-".join(map(str, sizes))
    print(f"model {name} ({count_params(model):,} params)  train {len(x_tr)}  val {len(x_val)}  "
          f"test {len(x_test)}  seed {args.seed}  dropout {args.dropout}  "
          f"weight decay {args.weight_decay}  early stopping {args.early_stopping or 'off'}")

    t0 = time.perf_counter()
    hist = train(model, loss, opt, x_tr, y_tr, epochs=args.epochs, batch_size=args.batch_size,
                 val=(x_val, y_val), schedule=cosine_decay(args.lr, args.epochs),
                 rng=rng, verbose=True, early_stopping=es)
    train_time = time.perf_counter() - t0
    # Final weights (the restored best epoch when early stopping), all in eval mode.
    train_loss_eval, train_acc_eval = evaluate(model, x_tr, y_tr, loss)
    val_loss, val_acc = evaluate(model, x_val, y_val, loss)
    test_loss, test_acc = evaluate(model, x_test, y_test, loss)
    best = int(np.argmin(hist["val_loss"]))
    print(f"train time {train_time:.1f}s  epochs run {len(hist['train_loss'])}  "
          f"best val loss {hist['val_loss'][best]:.4f} (epoch {best + 1})")
    print(f"final weights: train loss {train_loss_eval:.4f} acc {train_acc_eval:.4f}  "
          f"val loss {val_loss:.4f} acc {val_acc:.4f}  "
          f"gap (train - val acc) {100 * (train_acc_eval - val_acc):.2f} pts  "
          f"L2 term {l2_penalty(model.layers, args.weight_decay):.4f}")
    print(f"test loss {test_loss:.4f}  test acc {test_acc:.4f}")
    pred = model.predict(x_test).argmax(axis=1)
    per_class = [float(np.mean(pred[y_test == d] == d)) for d in range(10)]
    print("test acc per digit  " + "  ".join(f"{d}:{a:.4f}" for d, a in enumerate(per_class)))

    if args.json:
        result = {
            "model": name, "params": count_params(model), "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr, "momentum": args.momentum,
            "schedule": "cosine", "seed": args.seed, "val_size": args.val_size,
            "weight_decay": args.weight_decay, "dropout": args.dropout,
            "early_stopping_patience": args.early_stopping,
            "epochs_run": len(hist["train_loss"]), "best_val_loss_epoch": best + 1,
            "final_train_loss": train_loss_eval, "final_train_acc": train_acc_eval,
            "final_val_loss": val_loss, "final_val_acc": val_acc,
            "train_time_s": train_time, "test_loss": test_loss, "test_acc": test_acc,
            "test_acc_per_digit": per_class,
            "history": hist, "python": platform.python_version(), "numpy": np.__version__,
        }
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
    return test_acc


if __name__ == "__main__":
    main()
