"""Resample frame indices for a linear speed ramp (slow→fast or reverse)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def speed_ramp(frames: Sequence[T], *, out_len: int, start_speed: float = 0.5, end_speed: float = 2.0) -> list[T]:
    items = list(frames)
    if not items:
        return []
    m = max(1, int(out_len))
    # Integrate instantaneous speed to pick source indices
    speeds = np_linspace(float(start_speed), float(end_speed), m)
    pos = 0.0
    out: list[T] = []
    n = len(items)
    for sp in speeds:
        idx = int(pos) % n
        out.append(items[idx])
        pos += max(1e-6, float(sp))
    return out


def np_linspace(a: float, b: float, n: int) -> list[float]:
    if n == 1:
        return [a]
    return [a + (b - a) * i / (n - 1) for i in range(n)]
