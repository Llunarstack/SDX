"""Aspect ratio parse / snap helpers for responsive + aspect pack."""

from __future__ import annotations

import math
import re

_RATIO = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[:/xX]\s*(\d+(?:\.\d+)?)\s*$")


def parse_aspect(value: str | float | tuple[float, float]) -> float:
    """Return width/height as float."""
    if isinstance(value, (int, float)):
        v = float(value)
        if v <= 0:
            raise ValueError("aspect must be positive")
        return v
    if isinstance(value, tuple) and len(value) == 2:
        w, h = float(value[0]), float(value[1])
        if w <= 0 or h <= 0:
            raise ValueError("aspect sides must be positive")
        return w / h
    m = _RATIO.match(str(value))
    if not m:
        raise ValueError(f"cannot parse aspect {value!r}")
    w, h = float(m.group(1)), float(m.group(2))
    if w <= 0 or h <= 0:
        raise ValueError("aspect sides must be positive")
    return w / h


def size_for_aspect(aspect: float, *, long_edge: int) -> tuple[int, int]:
    """Integer size with given aspect and ``long_edge`` on the longer side."""
    if aspect <= 0 or long_edge <= 0:
        raise ValueError("aspect and long_edge must be positive")
    if aspect >= 1:
        w = long_edge
        h = max(1, int(round(long_edge / aspect)))
    else:
        h = long_edge
        w = max(1, int(round(long_edge * aspect)))
    return w, h


def nearest_standard(aspect: float, standards: list[float] | None = None) -> float:
    standards = standards or [1.0, 4 / 3, 3 / 2, 16 / 9, 9 / 16, 2 / 3, 21 / 9]
    return min(standards, key=lambda s: abs(math.log(s / aspect)))
