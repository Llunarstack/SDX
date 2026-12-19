"""Genesis wave 557: wrap_angle."""

from __future__ import annotations

from utils.world.wrap_angle import wrap_angle


def test_wrap_angle():
    assert abs(wrap_angle(270) - (-90)) < 1e-9
    assert abs(wrap_angle(-270) - 90) < 1e-9
