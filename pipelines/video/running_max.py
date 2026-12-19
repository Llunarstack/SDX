"""Inclusive running maximum over numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def running_max(frames: Sequence[float]) -> list[float]:
    out: list[float] = []
    cur: float | None = None
    for x in frames:
        v = float(x)
        cur = v if cur is None else max(cur, v)
        out.append(cur)
    return out
