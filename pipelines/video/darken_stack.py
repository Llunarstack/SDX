"""Darken blend stack across frames (min per channel)."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image

from pipelines.video.min_frame import min_frame


def darken_stack(frames: Sequence[Image.Image]) -> Image.Image:
    return min_frame(frames)
