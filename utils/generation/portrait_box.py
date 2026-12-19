"""True if size tuple is portrait."""

from __future__ import annotations


def portrait_box(size: tuple[int, int]) -> bool:
    return int(size[1]) > int(size[0])
