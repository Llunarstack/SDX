"""Genesis wave 731: wrap01f."""

from __future__ import annotations

from utils.world.wrap01f import wrap01f


def test_wrap01f():
    assert abs(wrap01f(1.25) - 0.25) < 1e-12
