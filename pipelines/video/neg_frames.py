"""Negate numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def neg_frames(frames: Sequence[float]) -> list[float]:
    return [-float(x) for x in frames]
