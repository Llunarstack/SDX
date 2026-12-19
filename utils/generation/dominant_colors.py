"""k-means-lite dominant color extraction (deterministic quantize)."""

from __future__ import annotations

from PIL import Image


def dominant_colors(img: Image.Image, *, k: int = 5, max_pixels: int = 10_000) -> list[tuple[int, int, int]]:
    """Return up to ``k`` RGB colors sorted by frequency (Pillow adaptive quantize)."""
    if k <= 0:
        return []
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    q = rgb.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    palette = q.getpalette()
    if not palette:
        return []
    counts: dict[int, int] = {}
    flat = getattr(q, "get_flattened_data", None)
    data = flat() if callable(flat) else q.getdata()
    for idx in data:
        counts[int(idx)] = counts.get(int(idx), 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    colors: list[tuple[int, int, int]] = []
    for idx, _ in ranked[:k]:
        o = idx * 3
        colors.append((int(palette[o]), int(palette[o + 1]), int(palette[o + 2])))
    return colors


def palette_hex(colors: list[tuple[int, int, int]]) -> list[str]:
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in colors]
