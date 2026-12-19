"""Build a dissolve sequence between two frames."""

from __future__ import annotations

from PIL import Image

from pipelines.video.frame_blend import blend_frames


def crossfade_frames(a: Image.Image, b: Image.Image, *, steps: int = 8) -> list[Image.Image]:
    n = max(2, int(steps))
    return [blend_frames(a, b, alpha=i / (n - 1)) for i in range(n)]
