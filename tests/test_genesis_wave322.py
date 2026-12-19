"""Genesis wave 322: mod."""

from __future__ import annotations

from utils.world.mod import mod


def test_mod():
    assert abs(mod(5.5, 2.0) - 1.5) < 1e-9
    assert abs(mod(-0.5, 1.0) - 0.5) < 1e-9
