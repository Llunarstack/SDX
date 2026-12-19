"""Genesis wave 717: nearly_equal."""

from __future__ import annotations

from utils.world.nearly_equal import nearly_equal


def test_nearly_equal():
    assert nearly_equal(1.0, 1.0 + 1e-12) is True
    assert nearly_equal(1.0, 2.0) is False
