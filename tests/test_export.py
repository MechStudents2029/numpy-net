import json

import numpy as np
import pytest

from numpy_net import (
    Dense, Dropout, ReLU, Sequential, Sigmoid, Tanh, activations, decode_array, encode_array,
    export_model, load_exported, save_exported,
)
from numpy_net.layers import Layer


def small_model(rng):
    return Sequential([Dense(6, 5, rng=rng), ReLU(), Dropout(0.5, rng=rng),
                       Dense(5, 4, rng=rng), Tanh(), Dense(4, 3, init="xavier", rng=rng),
                       Sigmoid()])


def test_encode_decode_roundtrip_is_float32():
    a = np.random.default_rng(0).standard_normal((3, 4))
    back = decode_array(encode_array(a), (3, 4))
    assert back.dtype == np.float32
    np.testing.assert_array_equal(back, a.astype(np.float32))


def test_encode_is_little_endian_row_major():
    # 1.0f is 0x3f800000 -> little-endian bytes 00 00 80 3f.
    s = encode_array(np.array([[1.0, 0.0]]))
    assert s == "AACAPwAAAAA="


def test_decode_rejects_wrong_size():
    with pytest.raises(ValueError):
        decode_array(encode_array(np.zeros(5)), (2, 3))


def test_export_skips_dropout_and_keeps_layout():
    d = export_model(small_model(np.random.default_rng(0)), meta={"note": "x"})
    assert [l["type"] for l in d["layers"]] == ["dense", "relu", "dense", "tanh", "dense", "sigmoid"]
    assert (d["layers"][0]["in"], d["layers"][0]["out"]) == (6, 5)
    assert d["meta"] == {"note": "x"}


def test_loaded_model_matches_original_to_float32_precision():
    rng = np.random.default_rng(1)
    model = small_model(rng)
    x = rng.standard_normal((10, 6))
    loaded = load_exported(export_model(model))
    # Only error source is rounding the weights to float32 (~6e-8 relative).
    np.testing.assert_allclose(loaded.predict(x), model.predict(x), rtol=1e-5, atol=1e-6)


def test_save_exported_writes_compact_json(tmp_path):
    model = small_model(np.random.default_rng(2))
    path = tmp_path / "m.json"
    save_exported(model, path)
    text = path.read_text()
    assert " " not in text  # compact separators
    x = np.random.default_rng(3).standard_normal((4, 6))
    np.testing.assert_allclose(load_exported(json.loads(text)).predict(x), model.predict(x),
                               rtol=1e-5, atol=1e-6)


def test_export_rejects_unknown_layer():
    class Weird(Layer):
        def forward(self, x):
            return x

    with pytest.raises(TypeError):
        export_model(Sequential([Weird()]))


def test_load_rejects_unknown_format():
    with pytest.raises(ValueError):
        load_exported({"format": "something-else", "layers": []})


def test_activations_lists_every_layer_in_eval_mode():
    rng = np.random.default_rng(4)
    model = small_model(rng).train()
    x = rng.standard_normal((2, 6))
    outs = activations(model, x)
    assert len(outs) == len(model.layers)
    np.testing.assert_array_equal(outs[2], outs[1])  # dropout is identity in eval mode
    np.testing.assert_allclose(outs[-1], model.predict(x))
    assert model.training  # mode restored


def test_float32_export_error_is_within_the_rounding_bound():
    """Why exporting float32 weights is safe: rounding each weight to float32
    changes it by at most u = 2**-24 relative, so for y = xW + b

        |Δy_j| <= u * (sum_i |x_i| |W_ij| + |b_j|).

    ReLU is 1-Lipschitz, so the hidden-layer error passes through unamplified
    and adds |Δh| |W2| at the next layer. Check that the measured logit error
    of a 2-layer net never exceeds that bound. A prediction can only flip when
    the top two logits are closer than the bound (0 of 10,000 MNIST test
    predictions changed for the demo model)."""
    u = 2.0 ** -24
    rng = np.random.default_rng(5)
    model = Sequential([Dense(784, 64, rng=rng), ReLU(), Dense(64, 10, init="xavier", rng=rng)])
    model.layers[0].params["b"][...] = rng.standard_normal(64) * 0.1
    x = rng.random((32, 784))
    loaded = load_exported(export_model(model))

    (W1, b1), (W2, b2) = [(l.params["W"], l.params["b"]) for l in model.layers[::2]]
    h = np.maximum(x @ W1 + b1, 0)
    dh_bound = u * (np.abs(x) @ np.abs(W1) + np.abs(b1))
    dlogit_bound = u * (np.abs(h) @ np.abs(W2) + np.abs(b2)) + dh_bound @ np.abs(W2) * (1 + u)

    err = np.abs(loaded.predict(x) - model.predict(x))
    assert (err <= dlogit_bound + 1e-12).all()
    assert err.max() > 0  # the rounding is real, just tiny
