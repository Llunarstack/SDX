"""Resize that never upscales past a max edge and never invents empty canvases."""

from __future__ import annotations

from PIL import Image


def safe_resize(
    img: Image.Image,
    *,
    max_edge: int | None = None,
    width: int | None = None,
    height: int | None = None,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
) -> Image.Image:
    """Resize with optional max-edge clamp. Exactly one of max_edge or width/height."""
    w, h = img.size
    if max_edge is not None:
        if max_edge <= 0:
            raise ValueError("max_edge must be positive")
        scale = min(1.0, max_edge / max(w, h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        if (nw, nh) == (w, h):
            return img.copy()
        return img.resize((nw, nh), resample)
    if width is None and height is None:
        raise ValueError("provide max_edge or width/height")
    if width is not None and height is not None:
        return img.resize((max(1, width), max(1, height)), resample)
    if width is not None:
        scale = width / w
        return img.resize((max(1, width), max(1, int(round(h * scale)))), resample)
    scale = height / h  # type: ignore[operator]
    return img.resize((max(1, int(round(w * scale))), max(1, height)), resample)  # type: ignore[arg-type]
