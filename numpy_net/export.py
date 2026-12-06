"""Export a trained ``Sequential`` to a compact JSON file that a browser can
load and run without NumPy (used by the web demo in ``web/``).

Format (``numpy-net/v1``)::

    {
      "format": "numpy-net/v1",
      "dtype": "float32", "byteorder": "little",
      "layers": [
        {"type": "dense", "in": 784, "out": 128,
         "W": "<base64 float32, row-major (in, out)>", "b": "<base64 float32 (out,)>"},
        {"type": "relu"},
        ...
      ],
      "meta": {...}
    }

Weights are stored as float32 (half the bytes of float64; the effect on
predictions is measured by ``examples/export_web.py``) and base64-encoded so
the whole model is one fetch. ``W`` is row-major with shape ``(in, out)``, the
same layout ``Dense`` uses for ``y = x @ W + b``.
"""

import base64
import json

import numpy as np

from .activations import ReLU, Sigmoid, Tanh
from .layers import Dense, Dropout
from .model import Sequential

FORMAT = "numpy-net/v1"
_ACTIVATIONS = {ReLU: "relu", Sigmoid: "sigmoid", Tanh: "tanh"}
_ACTIVATION_CLASSES = {v: k for k, v in _ACTIVATIONS.items()}


def encode_array(a):
    """float32 little-endian bytes of ``a`` (C order), base64-encoded."""
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def decode_array(s, shape):
    """Inverse of :func:`encode_array`; returns a float32 array of ``shape``."""
    a = np.frombuffer(base64.b64decode(s), dtype="<f4")
    if a.size != int(np.prod(shape)):
        raise ValueError(f"expected {int(np.prod(shape))} values for shape {shape}, got {a.size}")
    return a.reshape(shape).copy()


def export_model(model, meta=None):
    """Serialise ``model`` to a JSON-ready dict.

    Dropout layers are skipped: inverted dropout is the identity at eval time,
    so the exported network computes exactly what ``model.predict`` does.
    """
    layers = []
    for layer in model.layers:
        if isinstance(layer, Dense):
            w, b = layer.params["W"], layer.params["b"]
            layers.append({"type": "dense", "in": int(w.shape[0]), "out": int(w.shape[1]),
                           "W": encode_array(w), "b": encode_array(b)})
        elif isinstance(layer, Dropout):
            continue
        elif type(layer) in _ACTIVATIONS:
            layers.append({"type": _ACTIVATIONS[type(layer)]})
        else:
            raise TypeError(f"cannot export layer {type(layer).__name__}")
    return {"format": FORMAT, "dtype": "float32", "byteorder": "little",
            "layers": layers, "meta": dict(meta or {})}


def load_exported(d):
    """Rebuild a float64 ``Sequential`` from an exported dict (weights are the
    float32 values, upcast)."""
    if d.get("format") != FORMAT:
        raise ValueError(f"unsupported format {d.get('format')!r}")
    layers = []
    for spec in d["layers"]:
        if spec["type"] == "dense":
            layer = Dense(spec["in"], spec["out"], rng=np.random.default_rng(0))
            layer.params["W"][...] = decode_array(spec["W"], (spec["in"], spec["out"]))
            layer.params["b"][...] = decode_array(spec["b"], (spec["out"],))
            layers.append(layer)
        elif spec["type"] in _ACTIVATION_CLASSES:
            layers.append(_ACTIVATION_CLASSES[spec["type"]]())
        else:
            raise ValueError(f"unknown layer type {spec['type']!r}")
    return Sequential(layers)


def save_exported(model, path, meta=None):
    """Write :func:`export_model` output to ``path`` (compact JSON). Returns the dict."""
    d = export_model(model, meta)
    with open(path, "w") as f:
        json.dump(d, f, separators=(",", ":"))
    return d


def activations(model, x):
    """Outputs of every layer for input ``x`` in eval mode, as a list
    (used to check the browser forward pass layer by layer)."""
    was_training = model.training
    model.eval()
    try:
        outs, h = [], np.asarray(x, dtype=float)
        for layer in model.layers:
            h = layer.forward(h)
            outs.append(h)
        return outs
    finally:
        model.train(was_training)
