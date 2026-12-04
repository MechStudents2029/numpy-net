"""MNIST download + IDX parsing with only the standard library and NumPy.

The four original gzipped IDX files are fetched from a public mirror (no
login), checked against known sizes and SHA-256 digests, and cached on disk.
The cache directory defaults to ``$NUMPY_NET_DATA`` or ``./data`` (gitignored).

IDX format (http://yann.lecun.com/exdb/mnist/): a 4-byte magic number
``0x00 0x00 <dtype> <ndim>``, then ``ndim`` big-endian uint32 dimension sizes,
then the array data in row-major order, big-endian.
"""

import gzip
import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np

# IDX type code -> big-endian NumPy dtype
IDX_DTYPES = {
    0x08: np.dtype(">u1"),
    0x09: np.dtype(">i1"),
    0x0B: np.dtype(">i2"),
    0x0C: np.dtype(">i4"),
    0x0D: np.dtype(">f4"),
    0x0E: np.dtype(">f8"),
}

MNIST_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]

# name -> (size in bytes, sha256) of the gzipped files. The MD5s of these
# files match the ones published with torchvision's MNIST loader.
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": (
        9912422, "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"),
    "train-labels-idx1-ubyte.gz": (
        28881, "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"),
    "t10k-images-idx3-ubyte.gz": (
        1648877, "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
    "t10k-labels-idx1-ubyte.gz": (
        4542, "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
}


def parse_idx(data):
    """Parse raw (already decompressed) IDX bytes into a NumPy array."""
    data = bytes(data)
    if len(data) < 4 or data[0] != 0 or data[1] != 0:
        raise ValueError("not an IDX file: magic number must start with two zero bytes")
    code, ndim = data[2], data[3]
    if code not in IDX_DTYPES:
        raise ValueError(f"unknown IDX type code 0x{code:02x}")
    header = 4 + 4 * ndim
    if len(data) < header:
        raise ValueError("truncated IDX header")
    shape = tuple(int(d) for d in np.frombuffer(data, dtype=">u4", count=ndim, offset=4))
    dtype = IDX_DTYPES[code]
    expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if len(data) - header != expected:
        raise ValueError(
            f"IDX payload is {len(data) - header} bytes, expected {expected} for shape {shape}")
    arr = np.frombuffer(data, dtype=dtype, offset=header).reshape(shape)
    return arr.astype(dtype.newbyteorder("="))


def read_idx(path):
    """Read an IDX file from disk, transparently gunzipping ``*.gz``."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        return parse_idx(f.read())


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _verify(path, size, sha256):
    actual = path.stat().st_size
    if actual != size:
        raise ValueError(f"{path.name}: size {actual} != expected {size}")
    digest = sha256_file(path)
    if digest != sha256:
        raise ValueError(f"{path.name}: sha256 {digest} != expected {sha256}")


def default_data_dir():
    return Path(os.environ.get("NUMPY_NET_DATA", "data"))


def fetch(name, data_dir=None, files=None, mirrors=None, timeout=60):
    """Return the local path of ``name``, downloading and verifying it if needed.

    A cached file is re-verified; a corrupt cache entry is re-downloaded.
    Mirrors are tried in order; the first one that yields a verified file wins.
    """
    files = MNIST_FILES if files is None else files
    mirrors = MNIST_MIRRORS if mirrors is None else mirrors
    size, sha256 = files[name]
    data_dir = Path(default_data_dir() if data_dir is None else data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / name
    if path.exists():
        try:
            _verify(path, size, sha256)
            return path
        except ValueError:
            path.unlink()
    errors = []
    tmp = path.with_suffix(path.suffix + ".part")
    for base in mirrors:
        url = base + name
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            _verify(tmp, size, sha256)
            tmp.replace(path)
            return path
        except (OSError, ValueError) as e:
            errors.append(f"{url}: {e}")
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"could not fetch {name}:\n  " + "\n  ".join(errors))


def load_mnist(data_dir=None, normalize=True, flatten=True, download=True, **fetch_kwargs):
    """Load MNIST as ``(x_train, y_train), (x_test, y_test)``.

    Images are float64 in [0, 1] when ``normalize`` (raw uint8 otherwise),
    shaped ``(N, 784)`` when ``flatten`` (``(N, 28, 28)`` otherwise).
    Labels are int64 of shape ``(N,)``.
    """
    data_dir = Path(default_data_dir() if data_dir is None else data_dir)

    def get(name):
        if download:
            return read_idx(fetch(name, data_dir, **fetch_kwargs))
        return read_idx(data_dir / name)

    out = []
    for split in ("train", "t10k"):
        x = get(f"{split}-images-idx3-ubyte.gz")
        y = get(f"{split}-labels-idx1-ubyte.gz").astype(np.int64)
        if x.ndim != 3 or y.ndim != 1 or x.shape[0] != y.shape[0]:
            raise ValueError(f"unexpected {split} shapes: images {x.shape}, labels {y.shape}")
        if flatten:
            x = x.reshape(x.shape[0], -1)
        if normalize:
            x = x.astype(np.float64) / 255.0
        out.append((x, y))
    return tuple(out)
