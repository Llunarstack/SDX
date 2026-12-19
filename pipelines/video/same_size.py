"""True if all frames share the same size."""

from __future__ import annotations

from collections.abc import Sequence

from PIL import Image


def same_size(frames: Sequence[Image.Image]) -> bool:
    if not frames:
        return True
    size = frames[0].size
    return all(f.size == size for f in frames)
