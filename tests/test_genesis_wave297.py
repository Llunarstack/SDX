"""Genesis wave 297: remap."""

from __future__ import annotations

from utils.world.remap import remap


def test_remap():
    assert abs(remap(5, 0, 10, 0, 100) - 50) < 1e-9
    assert abs(remap(0, 0, 1, 10, 20) - 10) < 1e-9
