"""Exponential moving average over numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def ema_frames(frames: Sequence[float], alpha: float = 0.5) -> list[float]:
    a = float(np_clip_alpha(alpha))
    out: list[float] = []
    prev: float | None = None
    for x in frames:
        v = float(x)
        prev = v if prev is None else a * v + (1.0 - a) * prev
        out.append(prev)
    return out


def np_clip_alpha(alpha: float) -> float:
    return max(0.0, min(1.0, float(alpha)))
