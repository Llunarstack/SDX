"""Palette lock v0: extract and enforce a limited color palette on an image."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class Palette:
    colors: list[tuple[int, int, int]]  # RGB 0..255

    def to_hex(self) -> list[str]:
        return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in self.colors]


def extract_palette(image: Image.Image, n: int = 5) -> Palette:
    """Median-cut style via Pillow quantize."""
    q = image.convert("RGB").quantize(colors=max(2, n), method=Image.Quantize.MEDIANCUT)
    palette = q.getpalette() or []
    colors: list[tuple[int, int, int]] = []
    for i in range(n):
        base = i * 3
        if base + 2 >= len(palette):
            break
        colors.append((palette[base], palette[base + 1], palette[base + 2]))
    # Deduplicate while preserving order
    seen: set[tuple[int, int, int]] = set()
    uniq: list[tuple[int, int, int]] = []
    for c in colors:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return Palette(colors=uniq or [(0, 0, 0)])


def apply_palette(image: Image.Image, palette: Palette) -> Image.Image:
    if not palette.colors:
        return image.convert("RGB")
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    pal = np.array(palette.colors, dtype=np.float32)
    flat = arr.reshape(-1, 3)
    # Nearest palette color
    d = ((flat[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
    idx = d.argmin(axis=1)
    out = pal[idx].reshape(arr.shape).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")
