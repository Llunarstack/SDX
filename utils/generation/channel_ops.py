"""Per-channel extract/swap/mix for grading experiments."""

from __future__ import annotations

from PIL import Image


def extract_channel(image: Image.Image, channel: str) -> Image.Image:
    r, g, b = image.convert("RGB").split()
    ch = {"r": r, "g": g, "b": b, "red": r, "green": g, "blue": b}.get(channel.lower())
    if ch is None:
        raise ValueError(f"unknown channel {channel}")
    return Image.merge("RGB", (ch, ch, ch))


def swap_channels(image: Image.Image, order: str = "bgr") -> Image.Image:
    r, g, b = image.convert("RGB").split()
    mapping = {"r": r, "g": g, "b": b}
    order = order.lower()
    if len(order) != 3 or any(c not in mapping for c in order):
        raise ValueError("order must be permutation of rgb")
    return Image.merge("RGB", (mapping[order[0]], mapping[order[1]], mapping[order[2]]))


def mix_channels(
    image: Image.Image,
    *,
    matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
) -> Image.Image:
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    m = np.array(matrix, dtype=np.float32)
    flat = arr.reshape(-1, 3) @ m.T
    out = np.clip(flat.reshape(arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")
