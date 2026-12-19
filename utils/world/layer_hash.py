"""Content hashes for layer RGBA buffers (provenance / project_diff)."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from PIL import Image


def hash_image(img: Image.Image, *, algo: str = "sha256") -> str:
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    h = hashlib.new(algo)
    h.update(arr.tobytes())
    h.update(f"{arr.shape}".encode())
    return h.hexdigest()


def hash_layers(layers: list[Any], *, algo: str = "sha256") -> dict[str, str]:
    """Map layer name → content hash. Layers need ``name`` and ``image`` (PIL) attrs or dict keys."""
    out: dict[str, str] = {}
    for layer in layers:
        if isinstance(layer, dict):
            name = str(layer.get("name") or layer.get("id") or "")
            img = layer.get("image")
        else:
            name = str(getattr(layer, "name", None) or getattr(layer, "id", "") or "")
            img = getattr(layer, "image", None)
        if not name or img is None:
            continue
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        out[name] = hash_image(img, algo=algo)
    return out
