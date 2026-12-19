"""Decode delta-encoded numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def delta_decode(deltas: Sequence[float]) -> list[float]:
    vals = [float(x) for x in deltas]
    if not vals:
        return []
    out = [vals[0]]
    for d in vals[1:]:
        out.append(out[-1] + d)
    return out
