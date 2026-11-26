"""Compact, verified inputs and bit-exact adversarial artifacts.

Images remain in their source ZIP. Adversarial float32 bits are XOR-coded
against a verified reference input, byte-shuffled and losslessly DEFLATE-compressed.
The codec does not round, quantize, regenerate or change an attack.
"""

from __future__ import annotations

import atexit
import hashlib
import io
import os
import tempfile
import zipfile
from collections import OrderedDict
from pathlib import Path
from threading import RLock

import numpy as np
from PIL import Image

FORMAT = "float32-xor-byteplanes"
VERSION = 1
_KEYS = {"format", "version", "dtype", "shape", "clean_sha256", "adversarial_sha256", "delta"}
_ARCHIVES: OrderedDict[tuple, zipfile.ZipFile] = OrderedDict()
_ARCHIVE_LOCK = RLock()


def _close_archives() -> None:
    with _ARCHIVE_LOCK:
        while _ARCHIVES:
            _ARCHIVES.popitem(last=False)[1].close()


atexit.register(_close_archives)


def _image_bytes(path: str, member_name: str) -> bytes:
    source = Path(path).resolve()
    info = source.stat()
    key = (str(source), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    with _ARCHIVE_LOCK:
        archive = _ARCHIVES.pop(key, None)
        if archive is None:
            archive = zipfile.ZipFile(source)
        _ARCHIVES[key] = archive
        while len(_ARCHIVES) > 2:
            _ARCHIVES.popitem(last=False)[1].close()
        member = archive.getinfo(member_name)
        if member.file_size > 64 * 1024**2 or member.flag_bits & 1:
            raise ValueError("Image ZIP member is oversized or encrypted")
        return archive.read(member)


def _bytes_hash(value: np.ndarray) -> str:
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _float32(value: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.dtype != np.dtype("<f4") or not value.size:
        raise ValueError(f"{name} must be a nonempty little-endian float32 array")
    if not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1):
        raise ValueError(f"{name} must contain finite input values in [0, 1]")
    return np.ascontiguousarray(value)


def load_input(row: dict) -> np.ndarray:
    """Return the verified uint8 CHW letterbox, without an expanded disk cache."""
    if "image_archive" in row:
        encoded = _image_bytes(row["image_archive"], row["image_member"])
        if hashlib.sha256(encoded).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image source SHA256 mismatch: {row.get('id', row['image_member'])}")
        with Image.open(io.BytesIO(encoded)) as image:
            rgb = np.asarray(image.convert("RGB"))
        try:
            from .assets import letterbox
        except ImportError:
            from assets import letterbox
        value, _ = letterbox(rgb)
    elif "cache" in row:
        value = np.load(row["cache"], allow_pickle=False)
    else:
        raise ValueError("Input row has neither an image ZIP reference nor a legacy cache")
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[0] != 3:
        raise ValueError("Prepared input must be a uint8 CHW RGB array")
    value = np.ascontiguousarray(value)
    if "input_sha256" in row and _bytes_hash(value) != row["input_sha256"]:
        raise ValueError(f"Prepared input SHA256 mismatch: {row.get('id', 'unknown')}")
    return value


def load_reference(row: dict) -> np.ndarray:
    """Canonical CPU XOR reference; independent of the model's device normalization.

    CUDA float32 division may differ from CPU division by one ULP. This reference
    is used only for lossless encoding/decoding, never to replace attack inputs.
    """
    return load_input(row).astype(np.float32)[None] / np.float32(255)


def save_adversarial(path: Path, z_numpy_float32: np.ndarray, x_numpy_float32: np.ndarray) -> dict:
    """Atomically save losslessly compressed adversarial bits and integrity metadata."""
    path = Path(path)
    z = _float32(z_numpy_float32, "Adversarial input")
    x = _float32(x_numpy_float32, "Clean input")
    if z.shape != x.shape:
        raise ValueError("Adversarial and clean shapes differ")
    delta = np.bitwise_xor(z.view("<u4"), x.view("<u4"))
    planes = np.ascontiguousarray(delta.reshape(-1).view(np.uint8).reshape(-1, 4).T)
    clean_hash, adversarial_hash = _bytes_hash(x), _bytes_hash(z)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=path.name + ".", suffix=".tmp", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(
                handle,
                format=np.array(FORMAT),
                version=np.array(VERSION, dtype=np.int64),
                dtype=np.array("<f4"),
                shape=np.asarray(z.shape, dtype=np.int64),
                clean_sha256=np.array(clean_hash),
                adversarial_sha256=np.array(adversarial_hash),
                delta=planes,
            )
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return {
        "format": FORMAT,
        "version": VERSION,
        "dtype": "<f4",
        "shape": list(z.shape),
        "clean_sha256": clean_hash,
        "adversarial_sha256": adversarial_hash,
        "sha256": _file_hash(path),
        "bytes": path.stat().st_size,
    }


def load_adversarial(path: Path, clean: np.ndarray) -> np.ndarray:
    """Reconstruct and verify every float32 bit against the stored attack digest."""
    x = _float32(clean, "Clean input")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) != len(_KEYS) or {entry.filename for entry in entries} != {key + ".npy" for key in _KEYS}:
            raise ValueError("Unexpected adversarial archive members")
        if (
            any(entry.flag_bits & 1 for entry in entries)
            or sum(entry.file_size for entry in entries) > x.nbytes + 65536
        ):
            raise ValueError("Adversarial archive exceeds bounded decoded size")
        if any(entry.filename != "delta.npy" and entry.file_size > 4096 for entry in entries):
            raise ValueError("Oversized adversarial metadata")
    with np.load(path, allow_pickle=False) as stored:
        if str(stored["format"].item()) != FORMAT or int(stored["version"].item()) != VERSION:
            raise ValueError("Unsupported adversarial format/version")
        shape = stored["shape"]
        if str(stored["dtype"].item()) != "<f4" or shape.dtype != np.int64 or shape.ndim != 1:
            raise ValueError("Invalid adversarial dtype/shape metadata")
        if tuple(shape.tolist()) != x.shape:
            raise ValueError("Clean input shape does not match adversarial artifact")
        if str(stored["clean_sha256"].item()) != _bytes_hash(x):
            raise ValueError("Clean input SHA256 does not match adversarial artifact")
        delta = stored["delta"]
        if delta.dtype != np.uint8 or delta.shape != (4, x.size):
            raise ValueError("Invalid adversarial delta dtype/shape")
        words = np.ascontiguousarray(delta.T).view("<u4").reshape(x.shape)
        z = np.bitwise_xor(words, x.view("<u4")).view("<f4")
        if _bytes_hash(z) != str(stored["adversarial_sha256"].item()):
            raise ValueError("Reconstructed adversarial SHA256 mismatch")
    return _float32(z, "Reconstructed adversarial input")
