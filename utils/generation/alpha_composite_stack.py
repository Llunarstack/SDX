"""Composite an ordered list of RGBA layers bottom→top."""

from __future__ import annotations

from PIL import Image


def composite_stack(
    layers: list[Image.Image],
    *,
    size: tuple[int, int] | None = None,
    background: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Image.Image:
    if not layers and size is None:
        raise ValueError("need layers or size")
    if size is None:
        size = layers[0].size
    canvas = Image.new("RGBA", size, background)
    for layer in layers:
        rgba = layer.convert("RGBA")
        if rgba.size != size:
            rgba = rgba.resize(size, Image.Resampling.LANCZOS)
        canvas = Image.alpha_composite(canvas, rgba)
    return canvas
