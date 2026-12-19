"""Genesis wave 316: almost_equal."""

from __future__ import annotations

from utils.world.almost_equal import almost_equal


def test_almost_equal():
    assert almost_equal(1.0, 1.0 + 1e-9)
    assert not almost_equal(1.0, 1.1)
