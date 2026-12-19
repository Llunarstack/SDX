"""Genesis wave 482: erfc."""

from __future__ import annotations

from utils.world.erfc import erfc


def test_erfc():
    assert abs(erfc(0.0) - 1.0) < 1e-12
