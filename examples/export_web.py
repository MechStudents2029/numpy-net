"""Train the web-demo model on MNIST and export it for the browser.

Trains 784-128-10 (ReLU, SGD + momentum, cosine LR, L2 weight decay) with the
same code path as examples/train_mnist.py, then writes

    web/public/model.json    float32 weights (numpy_net.export format)
    web/public/samples.json  a few MNIST test digits with the NumPy outputs of
                             every layer, used by the JS parity test and by the
                             "MNIST sample" button in the demo

and prints the test accuracy of the float64 model and of the exported float32
weights (plus how many of the 10k test predictions change).

Run:
    python examples/export_web.py            # ~15 s on a laptop CPU
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_mnist import build_mlp  # noqa: E402

from numpy_net import (  # noqa: E402
    SGD, SoftmaxCrossEntropy, activations, cosine_decay, evaluate, export_model, load_exported,
    load_mnist, save_exported, softmax, train, train_val_split,
)

ROOT = Path(__file__).resolve().parent.parent


def pick_samples(x, y, per_class, rng):
    idx = []
    for d in range(10):
        idx.extend(rng.choice(np.flatnonzero(y == d), per_class, replace=False).tolist())
    return sorted(idx)


def export_for_web(model, x_test, y_test, out_dir, meta, samples_per_class=3, sample_seed=123):
    """Write model.json + samples.json to ``out_dir``. The test accuracy of the
    float64 model and of the float32 round-trip is measured and added to
    ``meta``. Returns ``(meta, samples)``."""
    loss = SoftmaxCrossEntropy()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exported = load_exported(export_model(model))
    _, acc64 = evaluate(model, x_test, y_test, loss)
    loss32, acc32 = evaluate(exported, x_test, y_test, loss)
    changed = int(np.sum(model.predict(x_test).argmax(1) != exported.predict(x_test).argmax(1)))
    meta = {**meta, "test_acc_float64": acc64, "test_acc_float32": acc32,
            "test_loss_float32": loss32, "test_predictions_changed_by_float32": changed}
    save_exported(model, out / "model.json", meta=meta)

    samples = []
    for i in pick_samples(x_test, y_test, samples_per_class, np.random.default_rng(sample_seed)):
        # Reference outputs use the float32 weights the browser loads and the
        # exact pixels saved (uint8 / 255; MNIST inputs are already this).
        pixels = np.round(x_test[i] * 255).astype(int)
        outs = activations(exported, pixels[None] / 255)
        logits = outs[-1][0]
        samples.append({
            "index": int(i), "label": int(y_test[i]),
            "pixels": pixels.tolist(),
            "hidden": [o[0].tolist() for o, layer in zip(outs[:-1], exported.layers[:-1])
                       if not layer.params],  # activation outputs
            "logits": logits.tolist(), "probs": softmax(logits[None])[0].tolist(),
            "pred": int(logits.argmax()),
        })
    with open(out / "samples.json", "w") as f:
        json.dump({"source": "MNIST test set", "model": meta.get("model"), "samples": samples}, f,
                  separators=(",", ":"))
    return meta, samples


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hidden", type=int, nargs="*", default=[128])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples-per-class", type=int, default=3)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=str(ROOT / "web" / "public"))
    args = p.parse_args(argv)

    (x_train, y_train), (x_test, y_test) = load_mnist(args.data_dir)
    rng = np.random.default_rng(args.seed)
    (x_tr, y_tr), (x_val, y_val) = train_val_split(x_train, y_train, args.val_size, rng=rng)
    sizes = [784, *args.hidden, 10]
    name = "-".join(map(str, sizes))
    model = build_mlp(sizes, rng)
    loss = SoftmaxCrossEntropy()
    opt = SGD(model.layers, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    t0 = time.perf_counter()
    train(model, loss, opt, x_tr, y_tr, epochs=args.epochs, batch_size=args.batch_size,
          val=(x_val, y_val), schedule=cosine_decay(args.lr, args.epochs), rng=rng, verbose=True)
    train_time = time.perf_counter() - t0

    meta = {
        "model": name, "activation": "relu", "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "momentum": args.momentum,
        "schedule": "cosine", "weight_decay": args.weight_decay, "seed": args.seed,
        "input": "28x28 grayscale, row-major, ink = 1.0, background = 0.0 (pixel / 255)",
        "train_time_s": round(train_time, 1),
        "python": platform.python_version(), "numpy": np.__version__,
    }
    out = Path(args.out_dir)
    meta, samples = export_for_web(model, x_test, y_test, out, meta, args.samples_per_class)
    size_kb = (out / "model.json").stat().st_size / 1024
    print(f"model {name}  train time {train_time:.1f}s")
    print(f"test acc float64 {meta['test_acc_float64']:.4f}  "
          f"float32 export {meta['test_acc_float32']:.4f}  "
          f"predictions changed {meta['test_predictions_changed_by_float32']}/{len(y_test)}")
    print(f"wrote {out / 'model.json'} ({size_kb:.0f} KB) and {len(samples)} samples")
    return meta


if __name__ == "__main__":
    main()
