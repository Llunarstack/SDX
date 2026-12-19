"""Genesis wave 713: remap_clamped."""

from __future__ import annotations

from utils.world.remap_clamped import remap_clamped


def test_remap_clamped():
    assert abs(remap_clamped(5, 0, 10, 0, 100) - 50.0) < 1e-9
