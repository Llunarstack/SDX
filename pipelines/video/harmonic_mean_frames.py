"""Harmonic mean of positive numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def harmonic_mean_frames(frames: Sequence[float], eps: float = 1e-12) -> float:
    vals = [float(x) for x in frames]
    if not vals:
        return 0.0
    if any(v <= 0.0 for v in vals):
        return 0.0
    return float(len(vals)) / sum(1.0 / max(v, float(eps)) for v in vals)
