"""Genesis wave 545: almost_zero."""

from __future__ import annotations

from utils.world.almost_zero import almost_zero


def test_almost_zero():
    assert almost_zero(1e-12) is True
    assert almost_zero(1.0) is False
