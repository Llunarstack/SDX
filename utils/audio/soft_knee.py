"""Soft-knee gain reduction curve for compressor stages."""

from __future__ import annotations


def soft_knee_gain(
    level_db: float,
    *,
    threshold_db: float = -12.0,
    ratio: float = 4.0,
    knee_db: float = 6.0,
) -> float:
    """Return gain in dB to apply (negative = reduction)."""
    x = float(level_db)
    t = float(threshold_db)
    r = max(1.0, float(ratio))
    k = max(0.0, float(knee_db))
    if k <= 0:
        if x <= t:
            return 0.0
        return (t - x) * (1.0 - 1.0 / r)
    # Soft knee width around threshold
    if x < (t - k / 2.0):
        return 0.0
    if x > (t + k / 2.0):
        return (t - x) * (1.0 - 1.0 / r)
    # Quadratic blend inside knee
    dx = x - t + k / 2.0
    return -((1.0 / r - 1.0) * (dx * dx) / (2.0 * k))
