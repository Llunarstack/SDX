"""True if value is not approximately zero."""

from __future__ import annotations

from utils.world.almost_zero import almost_zero


def nonzero(value: float, *, eps: float = 1e-9) -> bool:
    return not almost_zero(value, eps=eps)
