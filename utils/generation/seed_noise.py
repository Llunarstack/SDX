"""Deterministic PIL noise fields from integer seeds (preview / immune baselines)."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image


def seed_bytes(seed: int, n: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < n:
        out.extend(hashlib.sha256(f"{seed}:{counter}".encode()).digest())
        counter += 1
    return bytes(out[:n])


def noise_image(
    width: int,
    height: int,
    *,
    seed: int = 0,
    mode: str = "RGB",
) -> Image.Image:
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be positive")
    channels = {"L": 1, "RGB": 3, "RGBA": 4}.get(mode)
    if channels is None:
        raise ValueError(f"unsupported mode {mode!r}")
    raw = np.frombuffer(seed_bytes(seed, width * height * channels), dtype=np.uint8)
    arr = raw.reshape(height, width, channels) if channels > 1 else raw.reshape(height, width)
    return Image.fromarray(arr, mode=mode)
