"""Product of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def product_frames(frames: Sequence[float]) -> float:
    prod = 1.0
    for x in frames:
        prod *= float(x)
    return prod
