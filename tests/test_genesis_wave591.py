"""Genesis wave 591: cube."""

from __future__ import annotations

from utils.world.cube import cube


def test_cube():
    assert abs(cube(3) - 27.0) < 1e-12
