"""Build a horizontal strip of video frame thumbnails."""

from __future__ import annotations

from PIL import Image


def thumbnail_strip(
    frames: list[Image.Image],
    *,
    height: int = 64,
    gap: int = 2,
    bg: tuple[int, int, int] = (0, 0, 0),
    max_frames: int | None = 24,
) -> Image.Image:
    if not frames:
        return Image.new("RGB", (height, height), bg)
    selected = frames
    if max_frames is not None and len(frames) > max_frames:
        idxs = [int(round(i * (len(frames) - 1) / (max_frames - 1))) for i in range(max_frames)]
        selected = [frames[i] for i in idxs]
    thumbs: list[Image.Image] = []
    for fr in selected:
        w, h = fr.size
        scale = height / max(h, 1)
        tw = max(1, int(round(w * scale)))
        thumbs.append(fr.convert("RGB").resize((tw, height), Image.Resampling.LANCZOS))
    total_w = sum(t.width for t in thumbs) + gap * (len(thumbs) + 1)
    canvas = Image.new("RGB", (total_w, height + 2 * gap), bg)
    x = gap
    for t in thumbs:
        canvas.paste(t, (x, gap))
        x += t.width + gap
    return canvas
