"""Lighten blend stack across frames (max per channel). Alias of max_frame."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image

from pipelines.video.max_frame import max_frame


def lighten_stack(frames: Sequence[Image.Image]) -> Image.Image:
    return max_frame(frames)
