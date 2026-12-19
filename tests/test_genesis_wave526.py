"""Genesis wave 526: lerp_color."""

from __future__ import annotations

from utils.world.lerp_color import lerp_color


def test_lerp_color():
    assert lerp_color((0, 0, 0), (100, 50, 0), 0.5) == (50, 25, 0)
