"""Flipbook GIF writer from frame list (Pillow)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def write_gif(
    frames: list[Image.Image],
    out_path: str | Path,
    *,
    duration_ms: int = 100,
    loop: int = 0,
) -> Path:
    if not frames:
        raise ValueError("need frames")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs = [f.convert("RGB") for f in frames]
    imgs[0].save(
        out,
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=loop,
        format="GIF",
    )
    return out
