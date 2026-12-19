"""Perceptual-lite frame hashes for duplicate / hold detection."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image


def ahash(img: Image.Image, *, size: int = 8) -> str:
    """Average hash hex string."""
    gray = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    mean = float(arr.mean())
    bits = (arr >= mean).astype(np.uint8).flatten()
    # pack bits to bytes
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def dhash(img: Image.Image, *, size: int = 8) -> str:
    """Difference hash hex string."""
    gray = img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    packed = np.packbits(diff.astype(np.uint8).flatten())
    return packed.tobytes().hex()


def hamming(a: str, b: str) -> int:
    ba, bb = bytes.fromhex(a), bytes.fromhex(b)
    n = min(len(ba), len(bb))
    return sum(bin(ba[i] ^ bb[i]).count("1") for i in range(n)) + 8 * abs(len(ba) - len(bb))


def content_sha(img: Image.Image) -> str:
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    return hashlib.sha256(arr.tobytes()).hexdigest()
