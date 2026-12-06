"""The web export script on a tiny synthetic problem (no MNIST download)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
from export_web import export_for_web, pick_samples  # noqa: E402
from train_mnist import build_mlp  # noqa: E402

from numpy_net import load_exported, softmax  # noqa: E402


def fake_digits(n, rng):
    x = rng.random((n, 784))
    y = np.arange(n) % 10
    return x, y


def test_pick_samples_takes_k_per_class():
    rng = np.random.default_rng(0)
    _, y = fake_digits(100, rng)
    idx = pick_samples(None, y, 2, rng)
    assert len(idx) == 20 and len(set(idx)) == 20
    assert sorted(np.bincount(y[idx]).tolist()) == [2] * 10


def test_export_for_web_writes_model_and_consistent_samples(tmp_path):
    rng = np.random.default_rng(0)
    model = build_mlp([784, 16, 10], rng)
    x, y = fake_digits(50, rng)
    meta, samples = export_for_web(model, x, y, tmp_path, {"model": "784-16-10"},
                                   samples_per_class=1)

    exported = json.loads((tmp_path / "model.json").read_text())
    assert exported["meta"]["model"] == "784-16-10"
    assert 0.0 <= meta["test_acc_float32"] <= 1.0
    assert meta["test_predictions_changed_by_float32"] >= 0
    saved = json.loads((tmp_path / "samples.json").read_text())["samples"]
    assert len(saved) == len(samples) == 10

    net = load_exported(exported)
    for s in saved:
        xi = np.array(s["pixels"]) / 255
        np.testing.assert_allclose(xi, x[s["index"]], atol=0.5 / 255)
        # Reference outputs are exactly what the exported weights compute on
        # the saved uint8 pixels (what the browser test feeds in).
        logits = net.predict(xi[None])[0]
        np.testing.assert_allclose(s["logits"], logits, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s["probs"], softmax(logits[None])[0], atol=1e-12)
        assert len(s["hidden"]) == 1 and len(s["hidden"][0]) == 16
        assert min(s["hidden"][0]) >= 0  # post-ReLU
        assert s["pred"] == int(np.argmax(logits))
