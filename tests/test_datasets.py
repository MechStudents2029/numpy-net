"""IDX parsing and the download/verify path, all offline: tiny synthetic IDX
files are written to tmp_path and "downloaded" via file:// URLs."""

import gzip
import hashlib
import struct

import numpy as np
import pytest

from numpy_net import load_mnist, parse_idx, read_idx
from numpy_net.datasets import fetch


def idx_bytes(arr, code):
    arr = np.asarray(arr)
    header = struct.pack(">BBBB", 0, 0, code, arr.ndim) + struct.pack(f">{arr.ndim}I", *arr.shape)
    return header + arr.astype(arr.dtype.newbyteorder(">")).tobytes()


def test_parse_uint8_images():
    imgs = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    out = parse_idx(idx_bytes(imgs, 0x08))
    assert out.shape == (2, 3, 4) and out.dtype == np.uint8
    np.testing.assert_array_equal(out, imgs)


def test_parse_labels_1d():
    labels = np.array([7, 2, 1, 0, 4], dtype=np.uint8)
    np.testing.assert_array_equal(parse_idx(idx_bytes(labels, 0x08)), labels)


@pytest.mark.parametrize("dtype,code", [(np.int16, 0x0B), (np.int32, 0x0C),
                                        (np.float32, 0x0D), (np.float64, 0x0E)])
def test_parse_big_endian_types(dtype, code):
    arr = np.array([[-3, 1000], [70000 if dtype != np.int16 else 300, 0.5]]).astype(dtype)
    out = parse_idx(idx_bytes(arr, code))
    assert out.dtype == np.dtype(dtype)  # native byte order
    np.testing.assert_array_equal(out, arr)


def test_parse_header_is_big_endian():
    # dims 1 x 258: little-endian parsing would read 258 as 0x02010000
    data = bytes([0, 0, 0x08, 2, 0, 0, 0, 1, 0, 0, 1, 2]) + bytes(range(256)) + b"\x00\x01"
    assert parse_idx(data).shape == (1, 258)


@pytest.mark.parametrize("data,msg", [
    (b"\x01\x00\x08\x01\x00\x00\x00\x01\x00", "magic"),
    (b"\x00\x00\x07\x01\x00\x00\x00\x01\x00", "type code"),
    (b"\x00\x00\x08\x02\x00\x00\x00\x01", "truncated"),
    (b"\x00\x00\x08\x01\x00\x00\x00\x03\x00\x01", "payload"),
    (b"\x00\x00\x08\x01\x00\x00\x00\x01\x00\x01", "payload"),
])
def test_parse_rejects_bad_input(data, msg):
    with pytest.raises(ValueError, match=msg):
        parse_idx(data)


def test_read_idx_gz_and_plain(tmp_path):
    arr = np.arange(12, dtype=np.uint8).reshape(3, 4)
    raw = idx_bytes(arr, 0x08)
    (tmp_path / "a.idx").write_bytes(raw)
    (tmp_path / "a.idx.gz").write_bytes(gzip.compress(raw))
    np.testing.assert_array_equal(read_idx(tmp_path / "a.idx"), arr)
    np.testing.assert_array_equal(read_idx(tmp_path / "a.idx.gz"), arr)


def fake_mnist(root, n_train=6, n_test=4, seed=0):
    """Write tiny MNIST-shaped gz files to root/mirror and return (files, mirror_url, arrays)."""
    rng = np.random.default_rng(seed)
    mirror = root / "mirror"
    mirror.mkdir()
    arrays, files = {}, {}
    for split, n in (("train", n_train), ("t10k", n_test)):
        arrays[f"{split}-images-idx3-ubyte.gz"] = rng.integers(0, 256, (n, 28, 28), dtype=np.uint8)
        arrays[f"{split}-labels-idx1-ubyte.gz"] = rng.integers(0, 10, n, dtype=np.uint8)
    for name, arr in arrays.items():
        blob = gzip.compress(idx_bytes(arr, 0x08))
        (mirror / name).write_bytes(blob)
        files[name] = (len(blob), hashlib.sha256(blob).hexdigest())
    return files, mirror.as_uri() + "/", arrays


def test_load_mnist_from_file_mirror(tmp_path):
    files, url, arrays = fake_mnist(tmp_path)
    data_dir = tmp_path / "cache"
    (xtr, ytr), (xte, yte) = load_mnist(data_dir, files=files, mirrors=[url])
    assert xtr.shape == (6, 784) and xte.shape == (4, 784)
    assert xtr.dtype == np.float64 and 0.0 <= xtr.min() and xtr.max() <= 1.0
    np.testing.assert_allclose(xtr * 255, arrays["train-images-idx3-ubyte.gz"].reshape(6, -1))
    np.testing.assert_array_equal(yte, arrays["t10k-labels-idx1-ubyte.gz"])
    assert ytr.dtype == np.int64
    assert sorted(p.name for p in data_dir.iterdir()) == sorted(files)

    # second load works offline from the cache, raw + unflattened
    (xtr2, _), _ = load_mnist(data_dir, normalize=False, flatten=False, download=False)
    np.testing.assert_array_equal(xtr2, arrays["train-images-idx3-ubyte.gz"])


def test_fetch_falls_back_to_next_mirror(tmp_path):
    files, url, _ = fake_mnist(tmp_path)
    name = "train-labels-idx1-ubyte.gz"
    bad = (tmp_path / "missing").as_uri() + "/"
    path = fetch(name, tmp_path / "cache", files=files, mirrors=[bad, url])
    assert path.read_bytes() == (tmp_path / "mirror" / name).read_bytes()


def test_fetch_rejects_checksum_mismatch(tmp_path):
    files, url, _ = fake_mnist(tmp_path)
    name = "t10k-labels-idx1-ubyte.gz"
    size, _ = files[name]
    wrong = {name: (size, "0" * 64)}
    with pytest.raises(RuntimeError, match="sha256"):
        fetch(name, tmp_path / "cache", files=wrong, mirrors=[url])
    assert not any((tmp_path / "cache").iterdir())  # no partial file left behind


def test_fetch_replaces_corrupt_cache(tmp_path):
    files, url, _ = fake_mnist(tmp_path)
    name = "t10k-labels-idx1-ubyte.gz"
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / name).write_bytes(b"garbage")
    path = fetch(name, cache, files=files, mirrors=[url])
    assert path.read_bytes() == (tmp_path / "mirror" / name).read_bytes()


def test_load_mnist_rejects_mismatched_counts(tmp_path):
    # 6 training images but 5 labels: must fail loudly instead of silently misaligning
    files, url, _ = fake_mnist(tmp_path)
    name = "train-labels-idx1-ubyte.gz"
    blob = gzip.compress(idx_bytes(np.zeros(5, dtype=np.uint8), 0x08))
    (tmp_path / "mirror" / name).write_bytes(blob)
    files[name] = (len(blob), hashlib.sha256(blob).hexdigest())
    with pytest.raises(ValueError, match="unexpected train shapes"):
        load_mnist(tmp_path / "cache", files=files, mirrors=[url])
