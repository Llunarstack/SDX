"""True if size tuple is landscape."""

from __future__ import annotations


def landscape_box(size: tuple[int, int]) -> bool:
    return int(size[0]) > int(size[1])
