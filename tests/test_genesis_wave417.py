"""Genesis wave 417: cbrt."""

from __future__ import annotations

from utils.world.cbrt import cbrt


def test_cbrt():
    assert abs(cbrt(8) - 2) < 1e-9
    assert abs(cbrt(-8) + 2) < 1e-9
