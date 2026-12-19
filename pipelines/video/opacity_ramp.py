"""Build frames fading a single image from 0→1 opacity over black."""

from __future__ import annotations

from PIL import Image

from pipelines.video.frame_blend import blend_frames


def opacity_ramp(frame: Image.Image, *, steps: int = 8) -> list[Image.Image]:
    n = max(2, int(steps))
    black = Image.new("RGB", frame.size, (0, 0, 0))
    return [blend_frames(black, frame, alpha=i / (n - 1)) for i in range(n)]
