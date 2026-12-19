"""Elementwise reciprocal with eps floor."""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_frames(frames: Sequence[float], eps: float = 1e-12) -> list[float]:
    e = float(eps)
    out: list[float] = []
    for x in frames:
        v = float(x)
        if abs(v) < e:
            out.append(0.0)
        else:
            out.append(1.0 / v)
    return out
