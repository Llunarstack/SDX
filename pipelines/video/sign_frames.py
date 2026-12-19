"""Sign of numeric frames (-1, 0, 1)."""

from __future__ import annotations

from collections.abc import Sequence


def sign_frames(frames: Sequence[float]) -> list[float]:
    out: list[float] = []
    for x in frames:
        v = float(x)
        if v > 0.0:
            out.append(1.0)
        elif v < 0.0:
            out.append(-1.0)
        else:
            out.append(0.0)
    return out
