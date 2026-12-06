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
