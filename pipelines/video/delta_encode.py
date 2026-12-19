"""Delta-encode numeric frames (first absolute, then diffs)."""

from __future__ import annotations

from collections.abc import Sequence


def delta_encode(frames: Sequence[float]) -> list[float]:
    vals = [float(x) for x in frames]
    if not vals:
        return []
    out = [vals[0]]
    for i in range(1, len(vals)):
        out.append(vals[i] - vals[i - 1])
    return out
