"""Fade out to black over N frames."""

from __future__ import annotations

from PIL import Image

from pipelines.video.frame_blend import blend_frames


def fade_out_frames(frame: Image.Image, *, steps: int = 8) -> list[Image.Image]:
    n = max(2, int(steps))
    black = Image.new("RGB", frame.size, (0, 0, 0))
    return [blend_frames(frame, black, alpha=i / (n - 1)) for i in range(n)]
