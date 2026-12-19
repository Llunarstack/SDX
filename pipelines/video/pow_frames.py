"""Raise numeric frames to power."""

from __future__ import annotations

from collections.abc import Sequence


def pow_frames(frames: Sequence[float], exp: float) -> list[float]:
    e = float(exp)
    out: list[float] = []
    for x in frames:
        v = float(x)
        if v < 0.0 and e != int(e):
            out.append(0.0)
        else:
            out.append(v**e)
    return out
