"""Genesis wave 394: isinf."""

from __future__ import annotations

from utils.world.isinf import isinf


def test_isinf():
    assert isinf(float("inf"))
    assert not isinf(1.0)
