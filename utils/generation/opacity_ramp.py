"""Opacity / visibility ramps for temporal layer animation planning (not a renderer)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OpacityKey:
    t: float  # 0..1 normalized
    opacity: float


def eval_ramp(keys: list[OpacityKey], t: float) -> float:
    if not keys:
        return 1.0
    keys = sorted(keys, key=lambda k: k.t)
    if t <= keys[0].t:
        return float(keys[0].opacity)
    if t >= keys[-1].t:
        return float(keys[-1].opacity)
    for a, b in zip(keys, keys[1:]):
        if a.t <= t <= b.t:
            if b.t == a.t:
                return float(b.opacity)
            u = (t - a.t) / (b.t - a.t)
            return float(a.opacity * (1 - u) + b.opacity * u)
    return float(keys[-1].opacity)


def fade_in_out(*, hold: float = 0.7) -> list[OpacityKey]:
    """Standard fade-in / hold / fade-out keys."""
    hold = max(0.0, min(1.0, hold))
    edge = (1.0 - hold) / 2.0
    return [
        OpacityKey(0.0, 0.0),
        OpacityKey(edge, 1.0),
        OpacityKey(1.0 - edge, 1.0),
        OpacityKey(1.0, 0.0),
    ]


def sample_ramp(keys: list[OpacityKey], n: int) -> list[float]:
    if n <= 0:
        return []
    if n == 1:
        return [eval_ramp(keys, 0.0)]
    return [eval_ramp(keys, i / (n - 1)) for i in range(n)]
